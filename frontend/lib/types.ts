export type Role = "super_admin" | "traffic_officer" | "analyst";

export const ROLES: Role[] = ["super_admin", "traffic_officer", "analyst"];

export const ROLE_LABELS: Record<Role, string> = {
  super_admin: "Super Admin",
  traffic_officer: "Traffic Officer",
  analyst: "Analyst",
};

export interface SessionUser {
  id: string;
  email: string;
  full_name: string;
  role: Role;
  is_active?: boolean;
  last_login_at?: string | null;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  expires_in_minutes: number;
  user: SessionUser;
}

export type ViolationStatus =
  | "PENDING_REVIEW"
  | "VERIFIED"
  | "REJECTED"
  | "APPROVED"
  | "DUPLICATE"
  | "NOTIFIED";

/**
 * One stored challan, exactly as `services/contracts.EvidenceRecord.to_record()`
 * writes it (plus the availability flags `_with_evidence_availability` adds).
 *
 * This mirror is deliberately literal: it used to declare `captured_at`,
 * `confidence`, `owner` and `source_id` from the earlier six-service design,
 * none of which this backend has ever returned - so the capture time rendered as
 * an em dash on every case and no screen could show the evidence.
 */
export interface ViolationRecord {
  case_id: string;
  status: ViolationStatus;
  violation: string;
  vehicle_type: string | null;
  plate: string | null;
  gps: string | null;
  /** Capture time, formatted by the evidence generator as `YYYY-MM-DD HH:MM`. */
  time: string | null;
  track_id: number | null;
  /** Per-stage scores: vehicle, helmet, plate (box) and ocr. */
  confidences: Record<string, number>;
  helmet: { helmet: boolean; confidence: number; method: string; riders: number } | null;
  reasons: string[];
  reviewed_by: string | null;
  reviewed_at: string | null;
  review_note: string | null;
  /** Absolute paths on the server; never rendered, kept for audit/support. */
  proof: string | null;
  crop: string | null;
  plate_image: string | null;
  /** Browser-served paths under the API's `/evidence` mount. */
  proof_url: string | null;
  crop_url: string | null;
  frame_url: string | null;
  plate_image_url: string | null;
  /** Whether each file is actually on disk, so the UI can say "missing" rather
   * than render a broken image. */
  proof_available?: boolean;
  crop_available?: boolean;
  frame_available?: boolean;
  plate_image_available?: boolean;
}

export interface ViolationListResponse {
  count: number;
  total: number;
  offset: number;
  records: ViolationRecord[];
}

export interface PipelineStage {
  stage: string;
  model: string;
  input: string;
  output: string;
}

export interface PipelineResponse {
  stages: PipelineStage[];
}

export interface AnalyzeFrameResponse {
  cases: ViolationRecord[];
  count: number;
  summary: {
    frames_scanned: number;
    vehicles_tracked: number;
    violations_raised: number;
    cases_created: number;
    cases_verified: number;
    cases_rejected: number;
    skipped_by_cooldown: number;
    imgsz: number | null;
  };
}

export interface ChallanListResponse {
  records: ViolationRecord[];
  count: number;
}
