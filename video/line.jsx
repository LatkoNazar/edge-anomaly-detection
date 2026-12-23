import React from "react";
import {
  AbsoluteFill,
  Img,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
} from "remotion";
import data from "./cases.json";
const { cases, stats } = data;
const teal = "#53e1ba",
  red = "#ff865f",
  ink = "#0d1b23",
  gray = "#a8bac4";
const font = "DejaVu Sans, sans-serif",
  mono = "DejaVu Sans Mono, monospace";
const abs = (left, top, style = {}) => ({
  position: "absolute",
  left,
  top,
  ...style,
});
const label = { fontFamily: mono, fontSize: 21, letterSpacing: 2, color: gray };
const reject = (r) => r.score > r.limit;
function lane(x, sign) {
  const t = Math.min(1, Math.max(0, (x - 700) / 520));
  return 455 + sign * 146 * t * t * (3 - 2 * t);
}
function Benchmark({ time }) {
  const ease = (start) =>
    interpolate(time, [start, start + 0.46], [0, 1], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
  return (
    <AbsoluteFill
      style={{ background: ink, color: "#f5faf8", fontFamily: font }}
    >
      <div style={abs(90, 78, { ...label, color: teal })}>
        /// LINE 01 &nbsp; / &nbsp; VIRTUAL CAMERA BENCHMARK
      </div>
      <div
        style={abs(86, 139, {
          fontSize: 64,
          fontWeight: 700,
          letterSpacing: -2,
        })}
      >
        How fast can the station inspect?
      </div>
      <div style={abs(91, 252, { color: gray, fontSize: 29 })}>
        RTX 3050 Laptop · 640 × 480 input · 60 FPS · 30 seconds per run
      </div>
      {["exhaustive", "live"].map((key, i) => {
        const c = i ? teal : "#90bad0";
        return (
          <div
            key={key}
            style={abs(90, 365 + i * 138, { width: 1420, height: 98 })}
          >
            <div style={abs(0, 10, { fontWeight: 700, fontSize: 32 })}>
              {i ? "Dual Live" : "Full search"}
            </div>
            <div
              style={abs(283, 0, {
                background: "#233640",
                borderRadius: 8,
                width: 830,
                height: 65,
              })}
            >
              <div
                style={{
                  height: "100%",
                  width: ((830 * stats[key]) / 60) * ease(i * 0.1),
                  background: c,
                  borderRadius: 8,
                }}
              />
            </div>
            <div
              style={abs(1160, 0, {
                fontFamily: mono,
                fontSize: 48,
                color: c,
                fontWeight: 700,
              })}
            >
              {stats[key].toFixed(2)}
              <span style={{ fontSize: 26 }}> / s</span>
            </div>
          </div>
        );
      })}
      <div style={abs(90, 668, { fontSize: 36, fontWeight: 700 })}>
        {stats.frames.toLocaleString("en-US")} decisions in 30 seconds
      </div>
      <div style={abs(90, 745, { fontSize: 26, color: gray })}>
        All 1,725 MVTec AD decisions matched full search · 95.36% accuracy
      </div>
    </AbsoluteFill>
  );
}
export const Line = () => {
  const frame = useCurrentFrame(),
    { fps, durationInFrames } = useVideoConfig();
  const seconds = frame / fps;
  if (seconds >= 27) return <Benchmark time={seconds - 27} />;
  const scene = Math.floor(seconds / 9),
    f = ((seconds - scene * 9) * 300) / 9;
  const group = cases.slice(scene * 8, scene * 8 + 8);
  const pos = (i) => f * 12.3 - 90 - i * 260;
  const seen = group.filter((r, i) => pos(i) >= 580);
  const r = seen.at(-1);
  const color = r ? (reject(r) ? red : teal) : gray;
  const path = (s) =>
    "M -20 455 L700 455 C873 455 1047 " +
    (455 + s * 146) +
    " 1220 " +
    (455 + s * 146) +
    " H1650";
  return (
    <AbsoluteFill
      style={{
        background: ink,
        fontFamily: font,
        color: "#f5faf8",
        overflow: "hidden",
      }}
    >
      <div style={abs(62, 43, { ...label, color: teal })}>
        /// LINE 01 &nbsp; / &nbsp; INSPECTION REPLAY
      </div>
      <div
        style={abs(58, 78, {
          fontSize: 59,
          fontWeight: 700,
          letterSpacing: -2,
        })}
      >
        {["Bottle", "Metal nut", "Hazelnut"][scene]} inspection
      </div>
      <div
        style={abs(1080, 53, {
          width: 455,
          textAlign: "right",
          fontSize: 31,
          fontWeight: 700,
        })}
      >
        PatchCore Dual · Live
      </div>
      <div style={abs(1080, 105, { ...label, width: 455, textAlign: "right" })}>
        CUDA FP16 &nbsp; / &nbsp; INT8 STORAGE
      </div>
      <svg width="1600" height="900" style={abs(0, 0)}>
        <defs>
          <pattern
            id="dots"
            width="24"
            height="24"
            patternUnits="userSpaceOnUse"
          >
            <circle cx="4" cy="4" r="1.4" fill="#233640" />
          </pattern>
        </defs>
        <rect width="1600" height="539" y="166" fill="url(#dots)" />
        {[192, 180, 166].map((w, k) =>
          [-1, 1].map((s) => (
            <path
              key={s + ":" + k}
              d={path(s)}
              stroke={["#445966", "#15232b", "#273944"][k]}
              strokeWidth={w}
              fill="none"
            />
          )),
        )}
        {[-1, 1].map((s) => (
          <path
            key={s}
            d={path(s)}
            stroke="#314650"
            strokeWidth="154"
            strokeDasharray="5 42"
            strokeDashoffset={-f * 12.3}
            fill="none"
          />
        ))}
        <path d="M 580 324 V586" stroke="#63c8fc" strokeWidth="3" />
        <rect
          x="503"
          y="347"
          width="154"
          height="216"
          fill="#63c8fc"
          opacity=".08"
        />
      </svg>
      <div style={abs(488, 287, { ...label, color: "#89daff" })}>
        SCAN &nbsp; GATE
      </div>
      {[-1, 1].map((s, i) => (
        <div
          key={s}
          style={abs(1278, i ? 433 : 153, {
            color: i ? red : teal,
            fontSize: 30,
            fontWeight: 700,
          })}
        >
          {i ? "REJECT" : "PASS"} &nbsp;{" "}
          {seen.filter((v) => reject(v) === Boolean(i)).length}
        </div>
      ))}
      {group.map((item, i) => {
        const x = pos(i),
          active = x >= 580,
          c = active ? (reject(item) ? red : teal) : "#627783";
        return (
          <div
            key={i}
            style={abs(x - 76, lane(x, reject(item) ? 1 : -1) - 76, {
              width: 152,
              height: 152,
              boxSizing: "border-box",
              padding: 5,
              background: "#12232e",
              border: "4px solid " + c,
              borderRadius: 14,
              boxShadow: "0 8px 16px #07161d80",
            })}
          >
            <Img style={{ width: "100%", borderRadius: 6 }} src={item.src} />
            <div
              style={abs(6, 6, {
                background: c,
                color: active ? ink : "white",
                fontFamily: mono,
                fontSize: 17,
                fontWeight: 700,
                padding: "2px 7px",
                borderRadius: 4,
              })}
            >
              {String(i + 1).padStart(2, "0")}
            </div>
          </div>
        );
      })}
      <div
        style={abs(578, 329, {
          height: 252,
          width: 4,
          background: "#a2e6ff",
          boxShadow: "0 0 16px 4px #4ac6ff",
        })}
      />
      {[
        "DECISION",
        "SCORE / LIMIT",
        r?.rechecked ? "FULL RECHECK" : "GPU INFERENCE",
        "GROUND TRUTH",
      ].map((title, i) => (
        <div key={title} style={abs([62, 412, 858, 1190][i], 720)}>
          <div style={label}>{title}</div>
          <div
            style={{
              marginTop: 8,
              fontSize: 32,
              fontWeight: 700,
              color: i === 0 ? color : "white",
            }}
          >
            {r
              ? [
                  (reject(r) ? "Reject" : "Pass") + "  #0" + seen.length,
                  r.score.toFixed(3) + " / " + r.limit.toFixed(3),
                  r.ms.toFixed(2) + " ms",
                  r.ref.replaceAll("_", " "),
                ][i]
              : ["Scanning…", "—", "—", "—"][i]}
          </div>
        </div>
      ))}
      <div style={abs(62, 844, { fontSize: 18, color: gray })}>
        MVTec AD · MVTec Software GmbH · CC BY-NC-SA 4.0 · Resized samples with
        measured decisions · Illustrative belt speed
      </div>
      <div style={abs(1414, 840, label)}>0{scene + 1} / 03</div>
      <div
        style={abs(0, 895, {
          background: teal,
          height: 5,
          width: (1600 * (frame + 1)) / durationInFrames,
        })}
      />
    </AbsoluteFill>
  );
};
