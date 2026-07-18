import React, { useMemo, useState } from "react";
import { AlertTriangle, Download, FileImage, HardHat, ShieldAlert, ShieldCheck, UploadCloud } from "lucide-react";
import "./styles/siteguard.css";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

function StatCard({ label, value, tone, icon: Icon }) {
  return (
    <section className={`stat ${tone || ""}`}>
      <div className="statIcon"><Icon size={20} /></div>
      <div>
        <p>{label}</p>
        <strong>{value}</strong>
      </div>
    </section>
  );
}

const CLASS_GROUPS = {
  people: ["Person"],
  helmets: ["Hardhat", "NO-Hardhat"],
  vests: ["Safety Vest", "NO-Safety Vest"],
  masks: ["Mask", "NO-Mask"],
};

function Toggle({ label, checked, onChange }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span className="toggleTrack"><span /></span>
      <strong>{label}</strong>
    </label>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");
  const [layers, setLayers] = useState({
    people: true,
    helmets: true,
    vests: true,
    masks: false,
  });

  const annotatedSrc = useMemo(() => {
    if (!result?.annotated_image_base64) return "";
    return `data:image/jpeg;base64,${result.annotated_image_base64}`;
  }, [result]);

  const visibleDetections = useMemo(() => {
    if (!result?.detections) return [];
    const visible = new Set(
      Object.entries(layers)
        .filter(([, enabled]) => enabled)
        .flatMap(([key]) => CLASS_GROUPS[key])
    );
    return result.detections.filter((det) => visible.has(det.class_name));
  }, [layers, result]);

  function pickFile(nextFile) {
    if (!nextFile) return;
    setFile(nextFile);
    setPreview(URL.createObjectURL(nextFile));
    setResult(null);
    setError("");
  }

  async function runDetection() {
    if (!file) return;
    setStatus("processing");
    setError("");
    const form = new FormData();
    form.append("file", file);
    form.append("show_people", String(layers.people));
    form.append("show_helmets", String(layers.helmets));
    form.append("show_vests", String(layers.vests));
    form.append("show_masks", String(layers.masks));
    try {
      const response = await fetch(`${API_BASE}/detect/image`, { method: "POST", body: form });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Detection failed");
      setResult(payload);
      setStatus("success");
    } catch (err) {
      setError(err.message);
      setStatus("error");
    }
  }

  function downloadReport() {
    if (!result) return;
    const lines = [
      "SiteGuard AI PPE Detection Report",
      `Workers detected: ${result.summary.people}`,
      `Helmet violations: ${result.summary.helmet_violations}`,
      `Vest violations: ${result.summary.vest_violations}`,
      `Compliance score: ${result.summary.compliance_score}%`,
      "",
      ...result.detections.map((d) => `${d.class_name} ${d.confidence.toFixed(3)} [${d.bbox.map((v) => v.toFixed(1)).join(", ")}]`)
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/plain" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "siteguard-report.txt";
    link.click();
  }

  return (
    <main className="shell">
      <section className="hero">
        <div className="heroCopy">
          <span className="badge"><ShieldCheck size={16} /> SiteGuard AI</span>
          <h1>SiteGuard AI</h1>
          <p>Helmet and safety vest detection for construction-site safety.</p>
        </div>

        <div
          className="uploadPanel"
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => {
            event.preventDefault();
            pickFile(event.dataTransfer.files?.[0]);
          }}
        >
          <label className="dropZone">
            <input type="file" accept="image/*" onChange={(event) => pickFile(event.target.files?.[0])} />
            <UploadCloud size={34} />
            <strong>{file ? file.name : "Upload construction-site image"}</strong>
            <span>JPG, PNG, WEBP</span>
          </label>
          <button className="primaryBtn" onClick={runDetection} disabled={!file || status === "processing"}>
            <FileImage size={18} />
            {status === "processing" ? "Processing" : "Run Detection"}
          </button>
          <div className="layerControls" aria-label="Annotation layers">
            <Toggle label="People" checked={layers.people} onChange={(checked) => setLayers((current) => ({ ...current, people: checked }))} />
            <Toggle label="Helmets" checked={layers.helmets} onChange={(checked) => setLayers((current) => ({ ...current, helmets: checked }))} />
            <Toggle label="Vests" checked={layers.vests} onChange={(checked) => setLayers((current) => ({ ...current, vests: checked }))} />
            <Toggle label="Masks" checked={layers.masks} onChange={(checked) => setLayers((current) => ({ ...current, masks: checked }))} />
          </div>
          {error && <p className="error">{error}</p>}
        </div>
      </section>

      <section className="dashboard">
        <div className="imageGrid">
          <figure>
            <figcaption>Original</figcaption>
            {preview ? <img src={preview} alt="Original upload" /> : <div className="empty">No image selected</div>}
          </figure>
          <figure>
            <figcaption>Annotated Result</figcaption>
            {annotatedSrc ? <img src={annotatedSrc} alt="Annotated result" /> : <div className="empty">Awaiting detection</div>}
          </figure>
        </div>

        <div className="results">
          <div className="stats">
            <StatCard icon={ShieldCheck} label="Workers Detected" value={result?.summary.people ?? "-"} />
            <StatCard icon={HardHat} label="Helmet Violations" value={result?.summary.helmet_violations ?? "-"} tone="warn" />
            <StatCard icon={ShieldAlert} label="Vest Violations" value={result?.summary.vest_violations ?? "-"} tone="warn" />
            <StatCard icon={AlertTriangle} label="Compliance Score" value={result ? `${result.summary.compliance_score}%` : "-"} tone="score" />
          </div>

          <section className="violationPanel">
            <div>
              <h2>Violation Summary</h2>
              <p>{result?.summary.association_method || "Run detection to review worker-level PPE compliance."}</p>
            </div>
            <button className="ghostBtn" onClick={downloadReport} disabled={!result}>
              <Download size={18} /> Report
            </button>
          </section>

          <section className="tableWrap">
            <table>
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Confidence</th>
                  <th>Box</th>
                </tr>
              </thead>
              <tbody>
                {visibleDetections.map((det, index) => (
                  <tr key={`${det.class_name}-${index}`}>
                    <td>{det.class_name}</td>
                    <td>{(det.confidence * 100).toFixed(1)}%</td>
                    <td>{det.bbox.map((v) => Math.round(v)).join(", ")}</td>
                  </tr>
                ))}
                {!result && (
                  <tr>
                    <td colSpan="3">Detection results will appear here.</td>
                  </tr>
                )}
                {result && visibleDetections.length === 0 && (
                  <tr>
                    <td colSpan="3">No detections for the selected layers.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </section>
        </div>
      </section>
    </main>
  );
}

export default App;
