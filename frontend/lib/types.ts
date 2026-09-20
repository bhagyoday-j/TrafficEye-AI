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

export interface ViolationRecord {
  case_id: string;
  status: ViolationStatus;
  violation: string;
  vehicle_type: string | null;
  plate: string | null;
  gps: string | null;
  captured_at: string | null;
  confidence: number | null;
  confidences: Record<string, number>;
  helmet: { helmet: boolean; confidence: number; method: string; riders: number } | null;
  reasons: string[];
  owner: { name: string | null; phone: string | null; email: string | null };
  source_id: string | null;
  source_type: string | null;
  ingest_id: string | null;
  track_id: number | null;
  duplicate_of: string | null;
  reviewed_by: string | null;
  reviewed_at: string | null;
  review_note: string | null;
  created_at: string | null;
  proof: string | null;
  crop: string | null;
  frame: string | null;
  plate_image: string | null;
  clip: string | null;
  proof_url?: string | null;
  crop_url?: string | null;
  frame_url?: string | null;
  plate_image_url?: string | null;
  clip_url?: string | null;
  proof_available?: boolean;
  crop_available?: boolean;
  frame_available?: boolean;
  plate_image_available?: boolean;
  clip_available?: boolean;
  evidence_artifacts?: EvidenceArtifact[];
}

export interface EvidenceArtifact {
  kind: string;
  path: string;
  url: string | null;
  sha256: string | null;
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
