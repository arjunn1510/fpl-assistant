// Calls the FastAPI backend. Runs on the Next.js server only (used from Server Components).
// Types mirror backend/src/fpl/api/schemas.py.

export type Position = "GK" | "DEF" | "MID" | "FWD";

export type SquadPlayer = {
  element: number;
  name: string;
  team: number;
  position: Position;
  price: number;
  GW: number;
  n_fixtures: number;
  n_home: number;
  pred_points: number;
  availability: number;
  exp_minutes: number;
  limited_data: boolean;
  news: string;
  role: "XI" | "bench GK" | "bench 1" | "bench 2" | "bench 3";
  captain: boolean;
  vice_captain: boolean;
};

export type TransferOption = { transfers: number; points: number; hit: number; net: number; gain: number };

export type Advice = {
  team_id: number;
  gameweeks: number[];
  bank: number;
  free_transfers: number;
  free_transfers_estimated: boolean;
  squad: SquadPlayer[];
  options: TransferOption[];
  recommended_transfers: number;
  reasons: string[];
};

export type AdviceResult = { ok: true; advice: Advice } | { ok: false; error: string };

const API_URL = process.env.FPL_API_URL ?? "http://127.0.0.1:8000";
export const MAX_TEAM_ID = 100_000_000; // same cap as the API
export const MAX_FREE_TRANSFERS = 5;

export async function getAdvice(teamId: number, freeTransfers?: number): Promise<AdviceResult> {
  const url = new URL(`/advice/${teamId}`, API_URL);
  if (freeTransfers !== undefined) url.searchParams.set("free_transfers", String(freeTransfers));
  try {
    // The solver plus FPL calls can take a while on a cold cache, so allow 60 s before giving up.
    const res = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(60_000) });
    if (res.ok) return { ok: true, advice: (await res.json()) as Advice };
    // The API already returns short, generic messages in `detail`; show those, nothing else.
    const body: unknown = await res.json().catch(() => null);
    const detail = (body as { detail?: unknown } | null)?.detail;
    return { ok: false, error: typeof detail === "string" ? detail : "Something went wrong. Try again later." };
  } catch (err) {
    console.error("advice request failed", err);
    return { ok: false, error: "Can't reach the FPL Assistant API. Is the backend running?" };
  }
}
