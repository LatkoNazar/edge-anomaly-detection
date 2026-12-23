import React from "react";
import {
  AbsoluteFill,
  Img,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
} from "remotion";
import { cases, stats } from "./cases.json";
const amber = "#ffbd5d",
  red = "#ff775d",
  mint = "#73d9b0",
  ink = "#0d1117",
  white = "#f2efe6",
  gray = "#a2adb9",
  line = "#48515c";
const serif = '"Times New Roman",serif',
  mono = '"Liberation Mono",monospace';
const at = (left, top, style = {}) => ({
  position: "absolute",
  left,
  top,
  ...style,
});
const label = { fontFamily: mono, color: gray, fontSize: 21, letterSpacing: 1 };
const reject = (r) => r.score > r.limit;
const tone = (r) => (reject(r) ? red : mint);
const num = (i) => String(i).padStart(2, "0");
const stripe = (c) =>
  "repeating-linear-gradient(90deg," + c + " 0 6px, transparent 6px 10px)";
function Header({ scene }) {
  return (
    <>
      <svg width="48" height="48" viewBox="0 0 40 40" style={at(56, 22)}>
        {[0, 30, 60, 90, 120, 150].map((a) => (
          <ellipse
            key={a}
            cx="20"
            cy="20"
            rx="18"
            ry="7"
            stroke={amber}
            fill="none"
            strokeWidth="1.4"
            transform={`rotate(${a} 20 20)`}
          />
        ))}
      </svg>
      <div
        style={at(118, 30, {
          fontWeight: 800,
          fontSize: 29,
          letterSpacing: -1,
        })}
      >
        EDGE INSPECT
      </div>
      <div
        style={at(370, 34, {
          ...label,
          paddingLeft: 30,
          borderLeft: "1px solid " + line,
        })}
      >
        PATCHCORE DUAL LIVE
      </div>
      <div
        style={at(900, 34, {
          ...label,
          width: 644,
          textAlign: "right",
          color: amber,
        })}
      >
        FIG. {num(scene + 1)} &nbsp; / &nbsp;{" "}
        {scene === 3 ? "GPU BENCHMARK" : "INSPECTION REPLAY"}
      </div>
      <div
        style={at(56, 90, { width: 1488, borderTop: "1px solid " + line })}
      />
      <div
        style={at(53, 100, {
          fontSize: 77,
          letterSpacing: -3,
          fontFamily: serif,
        })}
      >
        {["Bottle", "Metal nut", "Hazelnut", "Inspection"][scene]}{" "}
        <em>{scene === 3 ? "throughput" : "inspection"}</em>
      </div>
      <div
        style={at(784, 127, {
          ...label,
          width: 760,
          textAlign: "right",
          lineHeight: 1.35,
        })}
      >
        {scene === 3 ? (
          <>
            RTX 3050 LAPTOP &nbsp; / &nbsp; VIRTUAL CAMERA
            <br />
            640 × 480 &nbsp; / &nbsp; 60 FPS &nbsp; / &nbsp; 30 S PER RUN
          </>
        ) : (
          <>
            MVTec AD &nbsp; / &nbsp; 08 SPECIMENS
            <br />
            CUDA FP16 &nbsp; / &nbsp; INT8 STORAGE
          </>
        )}
      </div>
    </>
  );
}
function Benchmark({ time }) {
  return (
    <>
      <div style={at(56, 246, { ...label, color: amber })}>
        COMPLETED DECISIONS PER SECOND
      </div>
      {[0, 15, 30, 45, 60].map((t) => (
        <div
          key={t}
          style={at(345 + t * 15, 304, {
            height: 291,
            borderLeft: "1px dashed " + line,
          })}
        >
          <span style={at(-10, 300, label)}>{t}</span>
        </div>
      ))}
      {["exhaustive", "live"].map((key, i) => {
        const c = i ? amber : gray,
          progress = interpolate(time, [0, 0.55], [0, 1], {
            extrapolateRight: "clamp",
          });
        return (
          <div key={key} style={at(56, 340 + 142 * i, { width: 1488 })}>
            <div style={at(0, 15, { fontSize: 36 })}>
              {i ? "Dual Live" : "Full search"}
            </div>
            <div
              style={at(289, 0, {
                width: 15 * stats[key] * progress,
                height: 70,
                background: stripe(c),
              })}
            />
            <div
              style={at(1240, 6, { fontFamily: mono, fontSize: 52, color: c })}
            >
              {stats[key].toFixed(2)}
            </div>
          </div>
        );
      })}
      <div
        style={at(56, 675, {
          borderTop: "1px solid " + line,
          width: 1488,
          paddingTop: 26,
          fontFamily: serif,
          fontSize: 52,
        })}
      >
        <span style={{ color: amber }}>
          {stats.frames.toLocaleString("en-US")}
        </span>{" "}
        decisions in 30 seconds
      </div>
      <div style={at(56, 798, { fontSize: 28, color: gray })}>
        All 1,725 MVTec AD decisions matched full search · 95.36% accuracy
      </div>
    </>
  );
}
const gate = 545;
function lane(x, sign) {
  const t = Math.min(1, Math.max(0, (x - 670) / 500));
  return 444 + sign * 119 * t * t * (3 - 2 * t);
}
function Conveyor({ scene, time }) {
  const group = cases.slice(8 * scene, 8 * scene + 8);
  const pos = (i) => 490 + 360 * time - i * 285;
  const seen = group.filter((_, i) => pos(i) >= gate);
  const r = seen.at(-1),
    color = r ? tone(r) : amber;
  const path = (s) =>
    `M0 444H670 C836.67 444 1003.33 ${444 + s * 119} 1170 ${444 + s * 119} H1600`;
  const ratio = r ? r.score / r.limit : 0;
  const max = Math.max(2, ratio * 1.1);
  return (
    <>
      <svg width="1600" height="900" style={at(0, 0)}>
        <defs>
          <pattern
            id="grid"
            width="30"
            height="30"
            patternUnits="userSpaceOnUse"
          >
            <path d="M0 30V0H30" stroke="#2a3747" fill="none" />
          </pattern>
        </defs>
        <rect y="210" width="1600" height="470" fill="#10161e" />
        <rect y="210" width="1600" height="470" fill="url(#grid)" />
        {[184, 180, 164].map((width, k) =>
          [-1, 1].map((s) => (
            <path
              key={k + ":" + s}
              d={path(s)}
              stroke={["#596574", ink, "#19212c"][k]}
              strokeWidth={width}
              fill="none"
            />
          )),
        )}
        {[-1, 1].map((s) => (
          <path
            key={s}
            d={path(s)}
            stroke="#323f4d"
            strokeDasharray="2 43"
            strokeWidth="158"
            strokeDashoffset={-360 * time}
            fill="none"
          />
        ))}
        <path stroke={line} d="M0 210H1600M0 680H1600" />
        <path
          d="M443 365v-23h24m156 0h24v23m0 158v23h-24m-156 0h-24v-23"
          stroke={amber}
          strokeWidth="3"
          fill="none"
        />
      </svg>
      <div
        style={at(440, 283, {
          ...label,
          color: amber,
          width: 210,
          textAlign: "center",
        })}
      >
        SCAN GATE
      </div>
      {group.map((item, i) => {
        const x = pos(i),
          c = x >= gate ? tone(item) : gray;
        return (
          <div
            key={item.name}
            style={at(x - 74, lane(x, reject(item) ? 1 : -1) - 74, {
              height: 148,
              width: 148,
              padding: 5,
              border: "3px solid " + c,
              background: ink,
              boxSizing: "border-box",
            })}
          >
            <Img src={item.src} style={{ width: "100%" }} />
            <div
              style={at(4, 4, {
                background: c,
                color: ink,
                fontFamily: mono,
                fontSize: 18,
                fontWeight: 700,
                padding: "2px 5px",
              })}
            >
              {num(i + 1)}
            </div>
          </div>
        );
      })}
      <div
        style={at(gate - 2, 320, {
          width: 4,
          height: 248,
          background: amber,
          boxShadow: "0 0 16px #ffbd5daa",
        })}
      />
      {[false, true].map((bad, i) => (
        <div
          key={i}
          style={at(i ? 1310 : 1045, 427, {
            ...label,
            color: bad ? red : mint,
            fontSize: 27,
            width: 230,
            textAlign: "right",
          })}
        >
          {bad ? "REJECT" : "PASS"} &nbsp;{" "}
          {num(seen.filter((v) => reject(v) === bad).length)}
        </div>
      ))}
      {[
        "DECISION",
        "SCORE / LIMIT",
        r?.rechecked ? "FULL RECHECK" : "GPU INFERENCE",
        "GROUND TRUTH",
      ].map((title, i) => (
        <div
          key={i}
          style={at([56, 409, 873, 1214][i], 705, {
            borderLeft: i ? "1px solid " + line : "none",
            paddingLeft: i ? 30 : 0,
            height: 105,
          })}
        >
          <div style={label}>{title}</div>
          <div
            style={{
              fontFamily: i ? mono : serif,
              fontSize: i ? 33 : 53,
              marginTop: i ? 14 : 3,
              color: i ? white : color,
            }}
          >
            {r
              ? [
                  (reject(r) ? "Reject" : "Pass") + "  #" + num(seen.length),
                  r.score.toFixed(3) + " / " + r.limit.toFixed(3),
                  r.ms.toFixed(2) + " ms",
                  r.ref.replaceAll("_", " "),
                ][i]
              : ["Scanning…", "—", "—", "—"][i]}
          </div>
          {i === 1 && (
            <div
              style={{
                width: 366,
                height: 10,
                marginTop: 11,
                background: "#28303b",
                position: "relative",
              }}
            >
              <div
                style={{
                  width: (100 * ratio) / max + "%",
                  height: 10,
                  background: stripe(color),
                }}
              />
              <div
                style={at(366 / max, -4, {
                  width: 2,
                  height: 18,
                  background: white,
                })}
              />
            </div>
          )}
        </div>
      ))}
      <div style={at(56, 839, { fontSize: 19, color: gray })}>
        MVTec AD · MVTec Software GmbH · CC BY-NC-SA 4.0 &nbsp; / &nbsp;
        Measured decisions · Illustrative belt speed
      </div>
      {group.map((item, i) => (
        <div
          key={i}
          style={at(1250 + i * 37, 846, {
            width: 29,
            height: 8,
            background: i < seen.length ? tone(item) : line,
          })}
        />
      ))}
    </>
  );
}
export const Line = () => {
  const frame = useCurrentFrame(),
    { fps, durationInFrames } = useVideoConfig();
  const seconds = frame / fps,
    scene = Math.floor(seconds / 9),
    time = seconds % 9;
  return (
    <AbsoluteFill
      style={{
        background: ink,
        color: white,
        fontFamily: "Arial, sans-serif",
        overflow: "hidden",
      }}
    >
      <Header scene={scene} />
      {scene === 3 ? (
        <Benchmark time={time} />
      ) : (
        <Conveyor scene={scene} time={time} />
      )}
      <div
        style={at(0, 896, {
          height: 4,
          width: (1600 * (frame + 1)) / durationInFrames,
          background: amber,
        })}
      />
    </AbsoluteFill>
  );
};
