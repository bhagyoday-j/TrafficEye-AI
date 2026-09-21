"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { API_BASE, getToken } from "@/lib/api";

// ---------------------------------------------------------------- wire types

export interface LiveDetection {
  track_id: number;
  vehicle_type: string;
  confidence: number;
  /** `[x1, y1, x2, y2]` in source-video pixels, not display pixels. */
  bbox: [number, number, number, number];
  violation: string | null;
  /** `null` for vehicles the helmet rule does not apply to (cars, buses, …). */
  helmet: boolean | null;
  helmet_confidence: number;
  helmet_method: string;
  riders: number;
}

export interface StreamStats {
  frames: number;
  vehicles_seen: number;
  violations_seen: number;
  cases_captured: number;
  helmet_inferences: number;
  last_frame_ms: number;
  imgsz: number | null;
}

export interface CapturedCase {
  case_id: string;
  status: string;
  violation: string;
  vehicle_type: string;
  plate: string;
  proof_url?: string | null;
  crop_url?: string | null;
  reasons?: string[];
  /** True when the server stored this by itself, rather than on a click. */
  automatic?: boolean;
}

export interface OcrStatus {
  engine: string;
  available: boolean;
  hint: string;
}

type ServerMessage =
  | {
      type: "ready";
      max_frame_bytes: number;
      helmet_refresh_frames: number;
      /** Whether a confirmed violation is stored without a click. */
      auto_capture: boolean;
      /** Consecutive violating frames required before that happens. */
      confirm_frames: number;
      stages: string[];
      role: string;
      ocr: OcrStatus;
    }
  | { type: "detections"; frame: number; detections: LiveDetection[]; stats: StreamStats }
  | { type: "capturing"; track_id: number; violation: string }
  | { type: "case"; track_id: number; record: CapturedCase; automatic?: boolean; stats: StreamStats }
  | { type: "reset"; stats: StreamStats }
  | { type: "pong" }
  | { type: "error"; message: string; track_id?: number };

export type LiveStatus = "idle" | "opening-camera" | "connecting" | "streaming" | "error";

/** WebSocket close codes the backend uses (see `api/stream.py`). */
export const CLOSE_UNAUTHORIZED = 4401;
export const CLOSE_FORBIDDEN = 4403;
export const CLOSE_BUSY = 4429;

function closeReason(code: number): string {
  if (code === CLOSE_UNAUTHORIZED) return "Your session expired. Sign in again.";
  if (code === CLOSE_FORBIDDEN) return "Your role is not allowed to open a live stream.";
  if (code === CLOSE_BUSY) return "The detector is at capacity. Close another stream or retry shortly.";
  return `The live connection closed (code ${code}).`;
}

/**
 * `http://host:8000` -> `ws://host:8000`. Deriving it from the API base keeps the
 * socket on the same host the REST calls use, including behind a proxy.
 */
export function streamUrl(): string {
  return `${API_BASE.replace(/^http/i, "ws")}/api/v1/stream/detect`;
}

// -------------------------------------------------------------- camera input

export interface CameraDevice {
  deviceId: string;
  label: string;
}

/**
 * Camera permission and the device list.
 *
 * `getUserMedia` only works in a secure context, and "it silently does nothing"
 * is the single most confusing failure for a phone testing this feature over a
 * LAN address - so the reason is surfaced instead of left to guesswork.
 */
export function useCameraDevices() {
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [permission, setPermission] = useState<"unknown" | "granted" | "denied">("unknown");

  const refresh = useCallback(async () => {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) return;
    const all = await navigator.mediaDevices.enumerateDevices();
    const cameras = all
      .filter((device) => device.kind === "videoinput")
      .map((device, index) => ({
        deviceId: device.deviceId,
        label: device.label || `Camera ${index + 1}`,
      }));
    setDevices(cameras);
    // Labels are only populated after permission is granted, so this doubles as
    // the permission probe.
    setPermission(cameras.some((camera) => camera.label && !/^Camera \d+$/.test(camera.label)) ? "granted" : "unknown");
  }, []);

  useEffect(() => {
    void refresh();
    const media = typeof navigator !== "undefined" ? navigator.mediaDevices : undefined;
    if (!media?.addEventListener) return;
    const onChange = () => void refresh();
    media.addEventListener("devicechange", onChange);
    return () => media.removeEventListener("devicechange", onChange);
  }, [refresh]);

  return { devices, permission, setPermission, refresh };
}

export function cameraSupportError(): string | null {
  if (typeof window === "undefined") return null;
  if (!window.isSecureContext) {
    return "Camera access needs a secure context. Open the dashboard over https or on localhost.";
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    return "This browser does not expose camera access (navigator.mediaDevices.getUserMedia is missing).";
  }
  return null;
}

// ------------------------------------------------------------ stream client

export interface LiveDetectionState {
  status: LiveStatus;
  error: string | null;
  detections: LiveDetection[];
  stats: StreamStats | null;
  captured: CapturedCase[];
  /** Rendered frames per second, measured on completed round trips. */
  fps: number;
  /** Detected per-frame latency reported by the server. */
  serverMs: number;
  messageCount: number;
  stages: string[];
  /** Whether plates can actually be read on the server. */
  ocr: OcrStatus | null;
  /** Whether the server stores a confirmed violation by itself. */
  autoCapture: boolean | null;
  /** Consecutive violating frames the server requires before storing one. */
  confirmFrames: number;
  /** Set while the server is building a challan, so the page can explain the
   *  pause: plate detection plus OCR takes seconds against a ~0.1s frame. */
  capturing: { track_id: number; violation: string } | null;
}

export interface LiveDetectionOptions {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  /**
   * Drawn *instead of* the camera when it holds a loaded image.
   *
   * The detector only recognises vehicles, so a webcam pointed at a room
   * correctly finds nothing - which is indistinguishable from a broken pipeline.
   * A still frame with a vehicle in it settles that question in one click.
   */
  stillRef: React.RefObject<HTMLImageElement | null>;
  deviceId: string | null;
  gps: string;
  /** Frames per second to push. CPU inference cannot keep up with 30, so this is
   *  deliberately below the camera rate. */
  targetFps: number;
  /** JPEG quality for the frames pushed to the detector. */
  quality: number;
  enabled: boolean;
}

/** Anything that can be drawn into the capture canvas. */
export type FrameSource = HTMLVideoElement | HTMLImageElement;

function sourceSize(source: FrameSource | null): { width: number; height: number } {
  if (!source) return { width: 0, height: 0 };
  if (source instanceof HTMLImageElement) {
    return { width: source.naturalWidth, height: source.naturalHeight };
  }
  return { width: source.videoWidth, height: source.videoHeight };
}

const DETECTION_COLOR = "#f59e0b";
const VIOLATION_COLOR = "#ef4444";
const COMPLIANT_COLOR = "#22c55e";

/**
 * Drives the live loop: capture a frame, send it, wait for detections, repeat.
 *
 * The loop is strictly one-frame-in-flight. Sending on a timer instead would
 * queue frames behind the CPU, so the overlay would lag further and further
 * behind the camera while claiming to be live.
 */
export function useLiveDetection({
  videoRef,
  stillRef,
  deviceId,
  gps,
  targetFps,
  quality,
  enabled,
}: LiveDetectionOptions) {
  const sourceRef = useRef<FrameSource | null>(null);
  const [state, setState] = useState<LiveDetectionState>({
    status: "idle",
    error: null,
    detections: [],
    stats: null,
    captured: [],
    fps: 0,
    serverMs: 0,
    messageCount: 0,
    stages: [],
    ocr: null,
    autoCapture: null,
    confirmFrames: 0,
    capturing: null,
  });

  const socketRef = useRef<WebSocket | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const timerRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const closedByUsRef = useRef(false);
  const frameTimesRef = useRef<number[]>([]);
  const optionsRef = useRef({ gps, quality, targetFps, enabled });
  optionsRef.current = { gps, quality, targetFps, enabled };

  const stop = useCallback(() => {
    closedByUsRef.current = true;
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    socketRef.current?.close();
    socketRef.current = null;
    inFlightRef.current = false;
    setState((previous) => ({ ...previous, status: "idle", detections: [] }));
  }, []);

  const send = useCallback((payload: unknown) => {
    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(payload));
  }, []);

  // -- the loop ----------------------------------------------------------
  const pump = useCallback(() => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN || inFlightRef.current) return;

    const settings = optionsRef.current;
    if (!settings.enabled) return;

    // A loaded still frame takes priority over the camera, so "use a sample" is a
    // property of the source rather than a second code path.
    const still = stillRef.current;
    const source: FrameSource | null =
      still && still.complete && still.naturalWidth > 0 ? still : videoRef.current;
    sourceRef.current = source;

    const { width, height } = sourceSize(source);
    // A camera that has not produced a frame yet reports 0x0; drawing that would
    // throw and end the loop permanently.
    if (!source || !width || !height) {
      timerRef.current = window.setTimeout(pump, 200);
      return;
    }

    let canvas = canvasRef.current;
    if (!canvas) {
      canvas = document.createElement("canvas");
      canvasRef.current = canvas;
    }
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const context = canvas.getContext("2d");
    if (!context) return;
    context.drawImage(source, 0, 0, width, height);

    inFlightRef.current = true;
    canvas.toBlob(
      async (blob) => {
        const activeSocket = socketRef.current;
        if (!blob || !activeSocket || activeSocket.readyState !== WebSocket.OPEN) {
          inFlightRef.current = false;
          return;
        }
        try {
          activeSocket.send(await blob.arrayBuffer());
        } catch {
          inFlightRef.current = false;
          return;
        }
        // The reply clears `inFlightRef`; a stall would freeze the loop, so a
        // timeout releases it and the round trip is simply skipped.
        window.setTimeout(() => {
          if (inFlightRef.current) inFlightRef.current = false;
        }, 4000);
      },
      "image/jpeg",
      Math.min(1, Math.max(0.3, optionsRef.current.quality)),
    );
  }, [stillRef, videoRef]);

  const scheduleNext = useCallback(() => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    const interval = 1000 / Math.max(1, optionsRef.current.targetFps);
    timerRef.current = window.setTimeout(() => {
      pump();
      scheduleNext();
    }, interval);
  }, [pump]);

  // -- connection --------------------------------------------------------
  useEffect(() => {
    if (!enabled) {
      stop();
      return;
    }
    const token = getToken();
    if (!token) {
      setState((previous) => ({ ...previous, status: "error", error: "You are not signed in." }));
      return;
    }

    closedByUsRef.current = false;
    setState((previous) => ({ ...previous, status: "connecting", error: null }));

    // The server uses this as the default GPS for anything captured on this
    // stream, so it has to go in the connect URL rather than only on the capture
    // message - otherwise a capture with no explicit GPS records none.
    const query = new URLSearchParams({ token });
    if (optionsRef.current.gps) query.set("gps", optionsRef.current.gps);
    const url = `${streamUrl()}?${query.toString()}`;
    const socket = new WebSocket(url);
    socket.binaryType = "arraybuffer";
    socketRef.current = socket;

    socket.onmessage = (event) => {
      let message: ServerMessage;
      try {
        message = JSON.parse(String(event.data)) as ServerMessage;
      } catch {
        return;
      }

      if (message.type === "ready") {
        setState((previous) => ({
          ...previous,
          status: "streaming",
          stages: message.stages,
          ocr: message.ocr ?? null,
          autoCapture: message.auto_capture ?? false,
          confirmFrames: message.confirm_frames ?? 0,
          error: null,
        }));
        scheduleNext();
        return;
      }

      if (message.type === "detections") {
        inFlightRef.current = false;
        const now = performance.now();
        const times = [...frameTimesRef.current, now].slice(-20);
        frameTimesRef.current = times;
        const span = times.length > 1 ? (now - times[0]) / 1000 : 0;
        setState((previous) => ({
          ...previous,
          detections: message.detections,
          stats: message.stats,
          serverMs: message.stats.last_frame_ms,
          fps: span > 0 ? (times.length - 1) / span : 0,
          messageCount: previous.messageCount + 1,
          status: "streaming",
        }));
        return;
      }

      if (message.type === "capturing") {
        setState((previous) => ({
          ...previous,
          capturing: { track_id: message.track_id, violation: message.violation },
        }));
        return;
      }

      if (message.type === "case") {
        setState((previous) => ({
          ...previous,
          captured: [{ ...message.record, automatic: message.automatic }, ...previous.captured].slice(0, 8),
          stats: message.stats,
          capturing: null,
        }));
        return;
      }

      if (message.type === "error") {
        inFlightRef.current = false;
        // A capture that failed still ends the "storing challan" state.
        setState((previous) => ({ ...previous, error: message.message, capturing: null }));
        return;
      }

      if (message.type === "pong") return;
    };

    socket.onerror = () => {
      if (closedByUsRef.current) return;
      setState((previous) => ({
        ...previous,
        status: "error",
        error: `Could not reach the live detector at ${streamUrl()}.`,
      }));
    };

    socket.onclose = (event) => {
      if (closedByUsRef.current) return;
      setState((previous) => ({
        ...previous,
        status: "error",
        detections: [],
        error: closeReason(event.code),
      }));
    };

    return () => {
      closedByUsRef.current = true;
      socket.close();
      socketRef.current = null;
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [enabled, deviceId, scheduleNext, stop]);

  const capture = useCallback(
    (trackId: number) => {
      send({ type: "capture", track_id: trackId, gps: optionsRef.current.gps || undefined });
    },
    [send],
  );

  const reset = useCallback(() => {
    frameTimesRef.current = [];
    send({ type: "reset", gps: gps || undefined });
    setState((previous) => ({
      ...previous,
      detections: [],
      captured: [],
      fps: 0,
      messageCount: 0,
      error: null,
      stats: null,
    }));
  }, [gps, send]);

  const dismissError = useCallback(() => setState((previous) => ({ ...previous, error: null })), []);

  const violations = useMemo(
    () => state.detections.filter((detection) => detection.violation !== null),
    [state.detections],
  );

  return { ...state, violations, capture, reset, stop, dismissError, sourceRef };
}

// -------------------------------------------------------------- overlay draw

/**
 * Draw the detections over the video.
 *
 * Boxes arrive in source-video pixels while the element is scaled by CSS, so
 * every coordinate is multiplied by `displayed / source`. Without that the
 * overlay silently drifts as soon as the video is not shown at its native size -
 * which is always on a laptop or phone.
 */
export function drawDetections(
  canvas: HTMLCanvasElement | null,
  source: FrameSource | null,
  detections: LiveDetection[],
  selectedTrackId: number | null,
): void {
  if (!canvas) return;
  const rect = source?.getBoundingClientRect();
  const displayWidth = Math.max(1, Math.round(rect?.width ?? canvas.clientWidth));
  const displayHeight = Math.max(1, Math.round(rect?.height ?? canvas.clientHeight));
  if (canvas.width !== displayWidth || canvas.height !== displayHeight) {
    canvas.width = displayWidth;
    canvas.height = displayHeight;
  }

  const context = canvas.getContext("2d");
  if (!context) return;
  context.clearRect(0, 0, canvas.width, canvas.height);

  const measured = sourceSize(source);
  const sourceWidth = measured.width || displayWidth;
  const sourceHeight = measured.height || displayHeight;
  const scaleX = canvas.width / sourceWidth;
  const scaleY = canvas.height / sourceHeight;
  const fontSize = Math.max(11, Math.round(canvas.width / 70));

  for (const detection of detections) {
    const [x1, y1, x2, y2] = detection.bbox;
    const left = x1 * scaleX;
    const top = y1 * scaleY;
    const width = Math.max(2, (x2 - x1) * scaleX);
    const height = Math.max(2, (y2 - y1) * scaleY);

    const colour = detection.violation
      ? VIOLATION_COLOR
      : detection.helmet === false
        ? VIOLATION_COLOR
        : detection.helmet === true
          ? COMPLIANT_COLOR
          : DETECTION_COLOR;

    context.lineWidth = selectedTrackId === detection.track_id ? 4 : 2;
    context.strokeStyle = colour;
    context.strokeRect(left, top, width, height);

    const parts = [`#${detection.track_id}`, detection.vehicle_type];
    if (detection.violation) parts.push(detection.violation.replace(/_/g, " "));
    else if (detection.helmet === true) parts.push("helmet");
    else if (detection.riders > 2) parts.push(`${detection.riders} riders`);
    parts.push(`${Math.round(detection.confidence * 100)}%`);
    const label = parts.join(" · ");

    context.font = `${fontSize}px ui-sans-serif, system-ui, sans-serif`;
    const textWidth = context.measureText(label).width;
    const labelHeight = fontSize + 8;
    const labelTop = Math.max(0, top - labelHeight);
    context.fillStyle = colour;
    context.fillRect(left, labelTop, Math.min(textWidth + 10, canvas.width - left), labelHeight);
    context.fillStyle = "#0b1020";
    context.fillText(label, left + 5, labelTop + fontSize + 1);
  }
}
