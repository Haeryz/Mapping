// 瀏覽器直接連 FastAPI，不經過 Next 轉送，少一趟複製照片的時間
export const API = process.env.NEXT_PUBLIC_API ?? "http://127.0.0.1:8000";

export type Node = { id: string; num: number | null; name: string; x: number; y: number; place: boolean };
export type FloorMap = { building: string; floor: string; width: number; height: number; note: string; nodes: Node[] };
export type Candidate = { location_id: string; score: number; matches: number; photo: string };
export type Located = {
  location_id: string | null; status: "localized" | "rejected"; score: number; matches: number;
  candidates: Candidate[]; timing_ms: { total: number }; cached: boolean;
};
export type Route = { path_nodes: string[]; distance_estimate: number; steps: string[] };

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(API + path, init);
  if (!r.ok) {
    const detail = await r.json().then((b) => b.detail, () => null);
    throw new Error(typeof detail === "string" ? detail : `伺服器錯誤（${r.status}）`);
  }
  return r.json();
}

export const getMap = (signal: AbortSignal) => call<FloorMap>("/map", { signal });
export const getRoute = (start: string, destination: string, signal: AbortSignal) =>
  call<Route>(`/route?${new URLSearchParams({ start, destination })}`, { signal });
export function localize(image: File, description: string, signal: AbortSignal) {
  const body = new FormData();
  body.set("image", image);
  body.set("description", description);
  return call<Located>("/localize", { method: "POST", body, signal });
}
export const photoUrl = (p: string) => `${API}/photo/${p.split("/").map(encodeURIComponent).join("/")}`;
