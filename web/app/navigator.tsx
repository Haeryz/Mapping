"use client";
import { useEffect, useRef, useState } from "react";
import { API, getMap, getRoute, localize, photoUrl, type FloorMap, type Located, type Route } from "./api";

const aborted = (e: unknown) => e instanceof DOMException && e.name === "AbortError";
const offline = (e: unknown) => e instanceof TypeError;
const message = (e: unknown) => (offline(e) ? "連不到定位伺服器，請確認它還在執行。" : e instanceof Error ? e.message : "發生錯誤，請再試一次。");

export default function Navigator() {
  const [map, setMap] = useState<FloorMap | null>(null);
  const [waiting, setWaiting] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [words, setWords] = useState("");
  const [asked, setAsked] = useState("");           // 停止打字後才送出的描述
  const [found, setFound] = useState<Located | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [start, setStart] = useState("");
  const [goal, setGoal] = useState("");
  const [route, setRoute] = useState<Route | null>(null);
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  // 伺服器載入模型要幾秒，還沒好就每秒再試
  useEffect(() => {
    const c = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const load = () => getMap(c.signal).then((m) => { setMap(m); setWaiting(false); }, (e) => {
      if (aborted(e)) return;
      setWaiting(true);
      timer = setTimeout(load, 1000);
    });
    load();
    return () => { c.abort(); clearTimeout(timer); };
  }, []);

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    const t = setTimeout(() => setAsked(words.trim()), 350);
    return () => clearTimeout(t);
  }, [words]);

  useEffect(() => {
    if (!file) return;
    const c = new AbortController();
    setBusy(true);
    setError("");
    localize(file, asked, c.signal).then(
      (r) => { setFound(r); setStart(r.location_id ?? ""); setBusy(false); },
      (e) => { if (!aborted(e)) { setFound(null); setStart(""); setError(message(e)); setBusy(false); } },
    );
    return () => c.abort();
  }, [file, asked]);

  useEffect(() => {
    setRoute(null);
    if (!start || !goal) return;
    const c = new AbortController();
    getRoute(start, goal, c.signal).then(setRoute, (e) => { if (!aborted(e)) setError(message(e)); });
    return () => c.abort();
  }, [start, goal]);

  function choose(f?: File | null) {
    if (!f) return;
    setFound(null);
    setStart("");
    setFile(f);
  }

  useEffect(() => {
    const paste = (e: ClipboardEvent) => choose([...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/")));
    window.addEventListener("paste", paste);
    return () => window.removeEventListener("paste", paste);
  }, []);

  const places = map?.nodes.filter((n) => n.place) ?? [];
  const at = (id: string) => map?.nodes.find((n) => n.id === id);
  const name = (id: string) => { const n = at(id); return n ? `${n.num} ${n.name}` : id; };
  const line = route?.path_nodes.map((id) => { const n = at(id)!; return `${n.x},${n.y}`; }).join(" ");
  const pick = (id: string) => (start ? setGoal(id) : setStart(id));
  const options = places.map((n) => <option key={n.id} value={n.id}>{n.num} {n.name}</option>);

  return (
    <main>
      <section className="panel" aria-label="導覽設定">
        <header>
          <h1>致遠樓 <b>1F</b></h1>
          <p>拍一張眼前的照片，找到你在哪裡。</p>
        </header>

        <div className={`drop${over ? " over" : ""}${file ? " has" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files[0]); }}>
          {file && preview && <img key={preview} src={preview} alt="你上傳的照片" onError={(e) => { e.currentTarget.hidden = true; }} />}
          <button type="button" onClick={() => input.current?.click()} disabled={!map}>{file ? "換一張照片" : "選擇照片"}</button>
          {!file && <span>也可以拖曳或貼上照片</span>}
          <input ref={input} type="file" accept="image/*,.heic" hidden
            onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} />
        </div>

        <label>補一句描述（可不填）
          <input type="text" value={words} maxLength={300} onChange={(e) => setWords(e.target.value)} placeholder="例如：我在 132 門口" />
        </label>

        <div className="result" aria-live="polite">
          {waiting && <p className="note">定位伺服器啟動中，請稍候。</p>}
          {error && <p className="note bad">{error}</p>}
          {busy && !found && <p className="note">比對照片中</p>}
          {found && <>
            <p className={found.status === "localized" ? "note good" : "note bad"}>
              {found.status === "localized" ? <>你可能在 <strong>{name(found.location_id!)}</strong></>
                : "無法可靠定位。請換個角度，拍到門牌或門口，或在下方自己選起點。"}
            </p>
            <h2>最像的 3 個位置</h2>
            <ul className="candidates">
              {found.candidates.map((c) => (
                <li key={c.location_id}>
                  <button type="button" aria-pressed={start === c.location_id} onClick={() => setStart(c.location_id)}>
                    <img src={photoUrl(c.photo)} alt="" />
                    <span>{name(c.location_id)}</span>
                    <small>吻合 {c.matches} 點，相似度 {c.score.toFixed(2)}</small>
                  </button>
                </li>
              ))}
            </ul>
            <p className="fine">相似度不是機率。{found.cached ? "沿用同一張照片的比對結果" : "定位"}花費 {Math.round(found.timing_ms.total)} ms。</p>
          </>}
        </div>

        <div className="ends">
          <label>起點<select value={start} disabled={!map} onChange={(e) => setStart(e.target.value)}><option value="">上傳照片，或自己選</option>{options}</select></label>
          <label>目的地<select value={goal} disabled={!map} onChange={(e) => setGoal(e.target.value)}><option value="">選擇目的地</option>{options}</select></label>
        </div>

        {route && <div className="route">
          {start !== goal && <p className="distance">約 <b>{Math.round(route.distance_estimate)}</b> 公尺</p>}
          <ol>{route.steps.map((s, i) => <li key={i}>{s}</li>)}</ol>
        </div>}
      </section>

      <section className="map" aria-label="一樓平面圖">
        {map && <svg viewBox={`0 0 ${map.width} ${map.height}`}>
          <image href={`${API}/floorplan`} width={map.width} height={map.height} />
          {line && start !== goal && <>
            <polyline points={line} className="casing" />
            <polyline key={line} points={line} pathLength={1} className="path" />
          </>}
          {places.map((n) => (
            <g key={n.id} role="button" tabIndex={0} aria-label={`${n.num} ${n.name}`}
              className={n.id === goal ? "goal" : n.id === start ? "start" : ""} transform={`translate(${n.x} ${n.y})`}
              onClick={() => pick(n.id)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(n.id); } }}>
              <title>{n.name}</title><circle r={n.id === goal || n.id === start ? 36 : 25} /><text dy=".35em">{n.num}</text>
            </g>
          ))}
        </svg>}
        <p className="fine"><i className="dot start" />起點 <i className="dot goal" />目的地。點地圖上的號碼也可以選。{map?.note}。課程原型，不可作為無障礙或緊急疏散導航。</p>
      </section>
    </main>
  );
}
