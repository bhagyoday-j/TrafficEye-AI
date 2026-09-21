"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { cameraSupportError, drawDetections, useCameraDevices, useLiveDetection } from "@/lib/live";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { StatusBadge } from "@/components/ui/status-badge";
import { SelectField } from "@/components/ui/select";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { FeedBack } from "@/components/ui/feedback";
import { cn, formatConfidence } from "@/lib/utils";
import { Video, VideoOff, Camera, X, AlertTriangle, Gauge, RefreshCw, CircleDot, Image as ImageIcon, Loader2 } from "lucide-react";

//: A bundled street photo. The detector only knows vehicles, so this is the quickest
//: way to see it working before pointing a camera at actual traffic.
const SAMPLE_FRAME = "/samples/street.jpg";

const QUALITY_OPTIONS = [
  { value: "0.5", label: "Low (fastest)" },
  { value: "0.7", label: "Balanced" },
  { value: "0.9", label: "High (sharpest)" },
];

const FPS_OPTIONS = [
  { value: "2", label: "2 fps (slowest CPU)" },
  { value: "4", label: "4 fps" },
  { value: "6", label: "6 fps" },
  { value: "10", label: "10 fps (fastest CPU)" },
];

export default function LiveDetectionPage() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const stillRef = useRef<HTMLImageElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [running, setRunning] = useState(false);
  const [sampleMode, setSampleMode] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [deviceId, setDeviceId] = useState<string | null>(null);
  const [gps, setGps] = useState("19.78,74.47");
  const [facingMode, setFacingMode] = useState<"environment" | "user">("environment");
  const [quality, setQuality] = useState("0.7");
  const [targetFps, setTargetFps] = useState("4");
  const [selected, setSelected] = useState<number | null>(null);

  const support = useMemo(() => cameraSupportError(), []);
  const { devices, setPermission, refresh } = useCameraDevices();

  const live = useLiveDetection({
    videoRef,
    stillRef,
    deviceId,
    gps,
    targetFps: Number(targetFps) || 4,
    quality: Number(quality) || 0.7,
    enabled: running || sampleMode,
  });

  // Streams a bundled photo of a street through the same socket, so the detector
  // can be seen working without a vehicle in front of the camera.
  const startSample = useCallback(() => {
    setCameraError(null);
    const image = stillRef.current;
    if (!image) return;
    image.src = SAMPLE_FRAME;
    image.onload = () => setSampleMode(true);
    image.onerror = () => setCameraError(`Could not load the sample frame at ${SAMPLE_FRAME}.`);
  }, []);

  const stopSample = useCallback(() => {
    setSampleMode(false);
    if (stillRef.current) stillRef.current.removeAttribute("src");
  }, []);

  // -- camera ------------------------------------------------------------
  const start = useCallback(async () => {
    setCameraError(null);
    setRunning(true);
    try {
      // Ask for the highest resolution the camera will give. The number plate is
      // the smallest thing this pipeline reads, and at 720p a rider filling a
      // third of the frame still leaves the plate around 50x20 px - measured on
      // real footage, and too small for OCR to resolve. The detector's own
      // inference size is capped independently, so a bigger frame buys plate
      // detail without costing extra detection time.
      const stream = await navigator.mediaDevices.getUserMedia({
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
          : { facingMode, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      streamRef.current = stream;
      setPermission("granted");
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play().catch(() => undefined);
      }
      void refresh();
    } catch (error) {
      setRunning(false);
      const name = error instanceof DOMException ? error.name : "";
      if (name === "NotAllowedError" || name === "SecurityError") {
        setCameraError("Camera permission was denied. Allow it in the browser, then start again.");
      } else if (name === "NotFoundError" || name === "OverconstrainedError") {
        setCameraError("No matching camera was found. Pick a different device.");
      } else if (name === "NotReadableError") {
        setCameraError("The camera is already in use by another application.");
      } else {
        setCameraError(error instanceof Error ? error.message : "Could not open the camera.");
      }
    }
  }, [deviceId, facingMode, refresh, setPermission]);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    if (stillRef.current) stillRef.current.removeAttribute("src");
    const overlay = overlayRef.current;
    const context = overlay?.getContext("2d");
    if (overlay && context) context.clearRect(0, 0, overlay.width, overlay.height);
    setSelected(null);
    setRunning(false);
    setSampleMode(false);
  }, []);

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  // Sample frames are drawn from an <img>, not the video, so the overlay has to be
  // redrawn when that source changes too.
  const overlaySource = sampleMode ? stillRef.current : videoRef.current;

  // -- overlay -----------------------------------------------------------
  useEffect(() => {
    drawDetections(overlayRef.current, overlaySource, live.detections, selected);
  }, [live.detections, selected, overlaySource, sampleMode]);

  const selectableDetections = live.detections.filter((detection) => detection.violation !== null);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold">Live detection</h2>
          <p className="text-sm text-muted-foreground">
            Run the detector on your camera. Vehicles are tracked frame to frame; the plate, evidence
            package and challan are built only when you capture a vehicle.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {sampleMode && (
            <Button variant="outline" onClick={stopSample} className="gap-1">
              <X size={14} /> Leave sample
            </Button>
          )}
          <Button onClick={startSample} variant={sampleMode ? "secondary" : "outline"} className="gap-1">
            <ImageIcon size={14} /> Sample frame
          </Button>
          {running ? (
            <Button variant="destructive" onClick={stop} className="gap-1">
              <VideoOff size={14} /> Stop camera
            </Button>
          ) : (
            <Button onClick={start} disabled={!!support} className="gap-1">
              <Video size={14} /> Start camera
            </Button>
          )}
        </div>
      </div>

      {support && <FeedBack status="warn" title="Live detection is unavailable here" description={support} />}
      {cameraError && <FeedBack status="error" title="Camera problem" description={cameraError} />}
      {live.error && <FeedBack status="warn" title="Detector" description={live.error} />}
      {live.ocr && !live.ocr.available && (
        <FeedBack
          status="warn"
          title="Number-plate reading is unavailable"
          description={
            <>
              <span className="block">{live.ocr.hint}</span>
              <span className="mt-1 block">
                Live boxes and violations still work, but every captured case will be
                rejected because a challan that cannot name a vehicle is not enforceable.
              </span>
            </>
          }
        />
      )}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <div className="space-y-4">
          <div className="relative overflow-hidden rounded-xl border bg-black">
            <video
              ref={videoRef}
              playsInline
              muted
              className={cn("block w-full max-h-[70vh] object-contain", sampleMode && "hidden")}
            />
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              ref={stillRef}
              alt="sample frame"
              className={cn("block w-full max-h-[70vh] object-contain", !sampleMode && "hidden")}
            />
            <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" />

            {!running && !sampleMode && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-neutral-300">
                <Camera size={40} />
                <p className="text-sm">Camera is off</p>
                <p className="text-xs text-neutral-500">
                  No vehicle to point at? Load the sample frame instead.
                </p>
              </div>
            )}

            {live.capturing && (
              <div className="absolute right-3 top-3 flex items-center gap-2 rounded-full bg-black/80 px-3 py-1 text-xs text-white">
                <Loader2 size={12} className="animate-spin" />
                storing {live.capturing.violation.replace(/_/g, " ").toLowerCase()} challan for
                #{live.capturing.track_id}
              </div>
            )}

            {(running || sampleMode) && (
              <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-black/70 px-3 py-1 text-xs text-white">
                <CircleDot
                  size={12}
                  className={cn(live.status === "streaming" ? "text-emerald-400" : "text-amber-400")}
                />
                {sampleMode ? "sample frame" : live.status === "streaming" ? "live" : live.status}
                <span className="text-neutral-400">·</span>
                <span>{live.fps.toFixed(1)} fps to detector</span>
                {live.serverMs > 0 && <span className="text-neutral-400">· {live.serverMs.toFixed(0)} ms/frame</span>}
              </div>
            )}
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-base flex items-center gap-2">
                  <Gauge size={16} /> Stream
                </CardTitle>
              </CardHeader>
              <CardContent className="grid grid-cols-2 gap-3 text-sm">
                <Stat label="Frames analysed" value={live.stats?.frames ?? 0} />
                <Stat label="Vehicles seen" value={live.stats?.vehicles_seen ?? 0} />
                <Stat label="Violations" value={live.stats?.violations_seen ?? 0} />
                <Stat label="Cases captured" value={live.stats?.cases_captured ?? 0} />
                <Stat label="Helmet checks" value={live.stats?.helmet_inferences ?? 0} />
                <Stat label="Inference size" value={live.stats?.imgsz ?? "—"} />
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-base flex items-center gap-2">
                  <AlertTriangle size={16} /> Violations on screen
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                {live.violations.length === 0 ? (
                  <div className="space-y-2 text-sm text-muted-foreground">
                    <p>{streamSummary(running, live.status, live.stats)}</p>
                    {running && live.status === "streaming" && !live.stats?.vehicles_seen && (
                      <p className="text-xs">
                        The detector only recognises <strong>vehicles</strong> — car, motorcycle,
                        scooter, bus, truck. Point the camera at a road or junction, or hold up a
                        photo of a vehicle. A room with no vehicle in shot correctly produces
                        nothing.
                      </p>
                    )}
                  </div>
                ) : (
                  live.violations.map((detection) => (
                    <button
                      key={detection.track_id}
                      onClick={() => {
                        setSelected(detection.track_id);
                        live.capture(detection.track_id);
                      }}
                      className={cn(
                        "flex w-full items-center justify-between gap-2 rounded-md border p-2 text-left text-sm transition-colors hover:bg-accent",
                        selected === detection.track_id && "border-destructive",
                      )}
                    >
                      <span>
                        <span className="font-semibold">{detection.violation?.replace(/_/g, " ")}</span>
                        <span className="ml-2 text-muted-foreground">
                          #{detection.track_id} {detection.vehicle_type}
                        </span>
                      </span>
                      <span className="text-xs text-muted-foreground">
                        {formatConfidence(detection.confidence)}
                      </span>
                    </button>
                  ))
                )}
                {live.autoCapture ? (
                  <p className="text-xs text-muted-foreground">
                    <strong>Auto-capture is on.</strong> Once the same violation holds for{" "}
                    {live.confirmFrames || "a few"} frames in a row, the plate is read and the challan
                    is stored without a click — which is why the stream pauses for a second or two.
                  </p>
                ) : (
                  selectableDetections.length > 0 && (
                    <p className="text-xs text-muted-foreground">
                      Clicking a vehicle builds the challan card: plate, OCR, evidence and verification.
                    </p>
                  )
                )}
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-base">Captured cases</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              {live.captured.length === 0 ? (
                <p className="text-sm text-muted-foreground">
                  {live.autoCapture
                    ? "Nothing captured yet. A violating vehicle is stored automatically as soon as one is confirmed."
                    : "Nothing captured yet. Trigger a capture from a violating vehicle above."}
                </p>
              ) : (
                live.captured.map((record) => (
                  <div key={record.case_id} className="rounded-lg border bg-card p-3 shadow-sm">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <Link href={`/violations/${record.case_id}`} className="font-semibold underline">
                          {record.case_id}
                        </Link>
                        <span className="text-sm">{record.violation.replace(/_/g, " ")}</span>
                        <span className="font-mono text-sm">{record.plate || "plate unreadable"}</span>
                        <StatusBadge status={record.status} />
                        {record.automatic && (
                          <span className="rounded bg-muted px-2 py-0.5 text-xs text-muted-foreground">
                            auto
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-3">
                        <Link
                          href={`/violations/${record.case_id}`}
                          className="text-xs text-muted-foreground underline"
                        >
                          open case
                        </Link>
                      </div>
                    </div>
                    {record.reasons && record.reasons.length > 0 && (
                      <ul className="mt-2 space-y-0.5 text-xs text-muted-foreground">
                        {record.reasons.map((reason) => (
                          <li key={reason}>· {reason}</li>
                        ))}
                      </ul>
                    )}
                    {record.crop_url && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={`${process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"}${record.crop_url}`}
                        alt={`evidence for ${record.case_id}`}
                        className="mt-2 max-h-40 rounded border object-contain"
                      />
                    )}
                  </div>
                ))
              )}
            </CardContent>
          </Card>
        </div>

        <div className="space-y-4">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-base">Camera & detection</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <label className="block space-y-1.5">
                <span className="text-sm font-medium">Camera</span>
                <SelectField
                  options={devices.map((device) => ({ value: device.deviceId, label: device.label }))}
                  placeholder="Default camera"
                  value={deviceId ?? ""}
                  onValueChange={(value) => setDeviceId(value || null)}
                  disabled={running}
                />
              </label>

              <div className="flex items-center gap-2">
                <Button
                  size="sm"
                  variant={facingMode === "environment" ? "default" : "outline"}
                  onClick={() => setFacingMode("environment")}
                  disabled={running}
                >
                  Rear
                </Button>
                <Button
                  size="sm"
                  variant={facingMode === "user" ? "default" : "outline"}
                  onClick={() => setFacingMode("user")}
                  disabled={running}
                >
                  Front
                </Button>
                <Button size="sm" variant="ghost" onClick={() => void refresh()} className="ml-auto gap-1">
                  <RefreshCw size={12} /> Rescan
                </Button>
              </div>

              <label className="block space-y-1.5">
                <span className="text-sm font-medium">Frame rate pushed to the detector</span>
                <SelectField
                  options={FPS_OPTIONS}
                  value={targetFps}
                  onValueChange={(value) => setTargetFps(value || "4")}
                />
                <span className="block text-xs text-muted-foreground">
                  Inference runs on the server CPU. Lower is smoother; the camera still displays at full rate.
                </span>
              </label>

              <label className="block space-y-1.5">
                <span className="text-sm font-medium">Frame quality</span>
                <SelectField options={QUALITY_OPTIONS} value={quality} onValueChange={(value) => setQuality(value || "0.7")} />
              </label>

              <label className="block space-y-1.5">
                <span className="text-sm font-medium">GPS of this camera</span>
                <Input value={gps} onChange={(event) => setGps(event.target.value)} placeholder="19.78,74.47" />
                <span className="block text-xs text-muted-foreground">
                  Stored on every case you capture from here.
                </span>
              </label>

              <div className="flex gap-2">
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    setSelected(null);
                    live.reset();
                  }}
                  disabled={!running}
                  className="gap-1"
                >
                  <X size={12} /> Clear tracks
                </Button>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-base">How this works</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-sm text-muted-foreground">
              <p>
                Each frame runs the fast stages only: vehicle detection, tracking, the helmet checkpoint
                and the rule engine. Boxes are drawn from the server&apos;s reply.
              </p>
              <p>
                The helmet checkpoint is the expensive step, so its verdict is cached per vehicle and
                refreshed every few frames. Cars skip it entirely - the rule cannot apply to them.
              </p>
              <p>
                Capturing a vehicle runs the remaining stages on the frame you are looking at: plate
                detection, OCR, evidence rendering and verification. A vehicle that is not in violation
                produces no case.
              </p>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}

/**
 * Say which of the three "nothing on screen" states we are actually in.
 *
 * They look identical in an empty overlay, but they need completely different
 * fixes: the camera is not running, frames are not reaching the detector, or the
 * detector is running fine and simply sees no vehicle.
 */
function streamSummary(running: boolean, status: string, stats: { frames: number; vehicles_seen: number } | null) {
  if (!running) return "Start the camera to begin.";
  if (status === "connecting") return "Connecting to the detector…";
  if (status !== "streaming") return "The detector connection is not open.";
  if (!stats || stats.frames === 0) {
    return "Connected. Waiting for the first frame from the camera…";
  }
  if (!stats.vehicles_seen) {
    return `Analysing frames (${stats.frames} so far) — no vehicle in shot yet.`;
  }
  return "Vehicles tracked, none in violation.";
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div>
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="font-semibold">{value}</div>
    </div>
  );
}
