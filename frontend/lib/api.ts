import type {
  AnalyzeFrameResponse,
  ChallanListResponse,
  LoginRequest,
  LoginResponse,
  PipelineResponse,
  SessionUser,
  ViolationRecord,
} from "./types";

export type { SessionUser };

export const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
export const APP_NAME = process.env.NEXT_PUBLIC_APP_NAME || "TrafficEye AI";

const TOKEN_KEY = "traficeye.token";
const USER_KEY = "traficeye.user";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }

  get isUnauthorized() {
    return this.status === 401;
  }

  get isForbidden() {
    return this.status === 403;
  }

  get isNotFound() {
    return this.status === 404;
  }
}

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string): void {
  window.localStorage.setItem(TOKEN_KEY, token);
}

export function clearTokens(): void {
  window.localStorage.removeItem(TOKEN_KEY);
  window.localStorage.removeItem(USER_KEY);
}

export function getStoredUser(): SessionUser | null {
  if (typeof window === "undefined") return null;
  const raw = window.localStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as SessionUser;
  } catch {
    return null;
  }
}

export function setStoredUser(user: SessionUser): void {
  window.localStorage.setItem(USER_KEY, JSON.stringify(user));
}

/**
 * Turn a relative evidence path from the API (`/evidence/CASE1/proof.jpg`) into
 * an absolute URL the browser can fetch from the API host.
 */
export function assetUrl(path: string | null | undefined): string | null {
  if (!path) return null;
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

function detailOf(payload: unknown, status: number): string {
  if (typeof payload === "string" && payload.trim()) return payload;
  if (payload && typeof payload === "object") {
    const detail = (payload as { detail?: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item) => (item && typeof item === "object" && "msg" in item ? String((item as { msg: unknown }).msg) : String(item)))
        .join("; ");
    }
  }
  return `Request failed with status ${status}`;
}

interface RequestInitJson extends Omit<RequestInit, "body"> {
  body?: unknown;
}

async function request<T>(path: string, options: RequestInitJson = {}): Promise<T> {
  const token = getToken();
  const isForm = options.body instanceof FormData;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (options.body !== undefined && !isForm) headers["Content-Type"] = "application/json";

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: options.method,
      headers,
      body: isForm ? (options.body as FormData) : options.body !== undefined ? JSON.stringify(options.body) : undefined,
      cache: "no-store",
    });
  } catch {
    throw new ApiError(0, `Cannot reach the TrafficEye API at ${API_BASE}. Is the service running?`);
  }

  if (response.status === 204) return undefined as T;

  const text = await response.text();
  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }

  if (!response.ok) {
    throw new ApiError(response.status, detailOf(payload, response.status));
  }

  return payload as T;
}

export const authApi = {
  login: (input: LoginRequest) =>
    request<LoginResponse>("/api/v1/auth/login", { method: "POST", body: input }),

  /** The account behind the stored token; used to reject an expired session. */
  me: () => request<SessionUser>("/api/v1/auth/me"),
};

export const pipelineApi = {
  stages: () => request<PipelineResponse>("/api/v1/pipeline"),
  analyzeFrame: (file: File, gps?: string, timestamp?: string) => {
    const form = new FormData();
    form.set("file", file);
    if (gps) form.set("gps", gps);
    if (timestamp) form.set("timestamp", timestamp);
    return request<AnalyzeFrameResponse>("/api/v1/analyze/frame", { method: "POST", body: form });
  },
};

export const challanApi = {
  list: (status?: string) => {
    const query = status ? `?status=${encodeURIComponent(status)}` : "";
    return request<ChallanListResponse>(`/api/v1/challans${query}`);
  },
  get: (caseId: string) => request<ViolationRecord>(`/api/v1/challans/${encodeURIComponent(caseId)}`),
  review: (caseId: string, decision: "approve" | "reject", note = "") =>
    request<{ case_id: string; status: string; previous_status: string }>(
      `/api/v1/challans/${encodeURIComponent(caseId)}/review`,
      { method: "POST", body: { decision, note } },
    ),
};
