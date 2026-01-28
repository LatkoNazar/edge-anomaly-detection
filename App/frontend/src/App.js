import React, { useEffect, useRef } from 'react';
import { useInspectionStream } from './hooks/useWebSocket';

// HIGH-CONTRAST CYBER-INDUSTRIAL COLORWAY
const COLORS = {
  bg: '#05070A',         // Deep Space Black
  panel: 'rgba(22, 30, 46, 0.9)', // Translucent Dark Slate
  border: '#1E293B',     // Slate Gray
  cyan: '#00E5FF',       // Luminous Cyan (Primary)
  mint: '#4DFFB4',       // Success Green
  warn: '#FF3D00',       // High-Vis Orange/Red (Anomaly)
  white: '#FFFFFF',      // Pure White (Data)
  textMuted: '#94A3B8'   // Muted Blue-Grey (Labels)
};

function App() {
  // Use 127.0.0.1 for local Windows stability
  const { data, sendMessage } = useInspectionStream('ws://127.0.0.1:8000/ws/stream');
  const canvasRef = useRef(null);

  const detections = data?.detections || [];
  const isAnomaly = detections.length > 0;
  const currentMode = data?.metrics.mode || 'INT8';

  // SET BROWSER TAB TITLE & ICON DIRECTLY FROM APP.JS
  useEffect(() => {
    document.title = "AI INSPECTOR";

    const link = document.querySelector("link[rel~='icon']") || document.createElement('link');
    link.rel = 'icon';
    // Using a Search/Scan icon for AI Inspector
    link.href = 'data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2280%22>🔍</text></svg>';
    document.getElementsByTagName('head')[0].appendChild(link);
  }, []);

  // CANVAS DRAWING LOGIC (Multiple Anomaly Support)
  useEffect(() => {
    if (!data || !canvasRef.current) return;
    const ctx = canvasRef.current.getContext('2d');
    const image = new Image();
    image.src = `data:image/jpeg;base64,${data.image}`;

    image.onload = () => {
      ctx.drawImage(image, 0, 0, 640, 480);

      detections.forEach(det => {
        // Glowing alert box
        ctx.shadowBlur = 15;
        ctx.shadowColor = COLORS.warn;
        ctx.strokeStyle = COLORS.warn;
        ctx.lineWidth = 6;
        ctx.strokeRect(...det.bbox);

        // High-vis anomaly tag
        ctx.shadowBlur = 0;
        ctx.fillStyle = COLORS.warn;
        ctx.fillRect(det.bbox[0], det.bbox[1] - 35, 130, 35);
        ctx.fillStyle = COLORS.white;
        ctx.font = 'bold 20px sans-serif';
        ctx.fillText("ANOMALY", det.bbox[0] + 8, det.bbox[1] - 10);
      });
    };
  }, [data, detections]);

  return (
    <div style={{
      backgroundColor: COLORS.bg,
      color: COLORS.white,
      width: '100vw',
      height: '100vh',
      padding: '25px',
      display: 'flex',
      flexDirection: 'column',
      overflow: 'hidden',
      boxSizing: 'border-box'
    }}>

      {/* HEADER: AI INSPECTOR branding */}
      <header style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'flex-end',
        height: '60px',
        marginBottom: '15px'
      }}>
        <div>
          <h1 style={{ margin: 0, fontSize: '30px', fontWeight: '900', letterSpacing: '2px' }}>
            <span style={{ color: COLORS.cyan }}>AI</span> INSPECTOR
            <span style={{ fontWeight: '200', fontSize: '18px', color: COLORS.textMuted, marginLeft: '15px' }}>
              by INI Team
            </span>
          </h1>
        </div>

        <div style={{ textAlign: 'right' }}>
           <div style={{ fontSize: '11px', fontWeight: 'bold', color: COLORS.textMuted, letterSpacing: '1px' }}>OPERATIONAL_STATUS</div>
           <div style={{
              color: isAnomaly ? COLORS.warn : COLORS.mint,
              fontWeight: 'bold',
              fontSize: '20px',
              textShadow: isAnomaly ? `0 0 15px ${COLORS.warn}` : 'none'
            }}>
              {isAnomaly ? '▲ ANOMALY DETECTED' : '● SYSTEM NOMINAL'}
           </div>
        </div>
      </header>

      {/* MAIN CONTENT AREA */}
      <div style={{ display: 'flex', gap: '25px', flex: 1, minHeight: 0 }}>

        {/* LEFT COLUMN: CAMERA & CONTROLS */}
        <div style={{ width: '640px', display: 'flex', flexDirection: 'column', gap: '15px' }}>
          <div style={{
            backgroundColor: '#000',
            borderRadius: '20px',
            padding: '10px',
            border: `2px solid ${isAnomaly ? COLORS.warn : COLORS.border}`,
            boxShadow: isAnomaly ? `0 0 30px ${COLORS.warn}33` : 'none',
            transition: '0.3s border-color'
          }}>
            <canvas ref={canvasRef} width="640" height="480" style={{
              borderRadius: '12px',
              width: '100%',
              height: 'auto',
              display: 'block'
            }} />
          </div>

          <div style={{ display: 'flex', gap: '15px' }}>
            <button onClick={() => sendMessage('FP32')} style={btnStyle(currentMode === 'FP32')}>
              BASELINE FP32
            </button>
            <button onClick={() => sendMessage('INT8')} style={btnStyle(currentMode === 'INT8')}>
              OPTIMIZED INT8
            </button>
          </div>
        </div>

        {/* RIGHT COLUMN: ANALYTICS SIDEBAR */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '20px' }}>

          {/* LATENCY PANEL */}
          <div style={panelStyle}>
            <div style={{ fontSize: '13px', color: COLORS.cyan, fontWeight: 'bold', letterSpacing: '1px' }}>INFERENCE LATENCY</div>
            <div style={{ fontSize: '80px', fontWeight: '900', color: COLORS.white, lineHeight: '1.1' }}>
              {data?.metrics.latency.toFixed(1)}<span style={{ fontSize: '24px', color: COLORS.textMuted }}>ms</span>
            </div>
            <div style={{ width: '60px', height: '4px', background: COLORS.cyan, marginTop: '10px' }} />
          </div>

          {/* HARDWARE TELEMETRY PANEL */}
          <div style={panelStyle}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '20px', alignItems: 'center' }}>
                <div style={{ fontSize: '13px', color: COLORS.textMuted, fontWeight: 'bold' }}>EDGE TELEMETRY</div>
                <div style={{ fontSize: '11px', color: COLORS.cyan, opacity: 0.8 }}>{data?.metrics.platform}</div>
            </div>
            <MetricLine label="CPU" val={data?.metrics.cpu} />
            <MetricLine label="GPU" val={data?.metrics.gpu} />
            <MetricLine label="MEM" val={data?.metrics.ram} />
          </div>

          {/* DECISION CARD */}
          <div style={{
            ...panelStyle,
            flex: 1,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'center',
            textAlign: 'center',
            backgroundColor: isAnomaly ? COLORS.warn : COLORS.panel,
            borderColor: isAnomaly ? COLORS.warn : COLORS.border,
            transition: 'background-color 0.2s'
          }}>
            <div style={{ fontSize: '14px', fontWeight: 'bold', color: isAnomaly ? COLORS.white : COLORS.textMuted, marginBottom: '10px' }}>QUALITY DECISION</div>
            <div style={{ fontSize: '56px', fontWeight: '900', color: COLORS.white }}>
              {isAnomaly ? 'REJECT' : 'PASS'}
            </div>
            {isAnomaly && <div style={{ fontSize: '18px', fontWeight: 'bold', color: COLORS.white }}>{detections.length} ANOMALIES FOUND</div>}
          </div>

        </div>
      </div>
    </div>
  );
}

// Sub-component for Hardware Progress Bars
const MetricLine = ({ label, val }) => (
  <div style={{ display: 'flex', alignItems: 'center', gap: '15px', marginBottom: '15px' }}>
    <span style={{ width: '40px', fontSize: '13px', fontWeight: 'bold', color: COLORS.cyan }}>{label}</span>
    <div style={{ flex: 1, height: '6px', background: '#0F172A', borderRadius: '3px', border: '1px solid #1E293B' }}>
      <div style={{
        width: `${val || 0}%`,
        height: '100%',
        background: COLORS.white,
        boxShadow: `0 0 12px ${COLORS.white}88`,
        transition: 'width 0.4s cubic-bezier(0.4, 0, 0.2, 1)'
      }} />
    </div>
    <span style={{ fontSize: '13px', color: COLORS.white, width: '45px', textAlign: 'right', fontWeight: 'bold' }}>{val || 0}%</span>
  </div>
);

// CSS Component Styles
const panelStyle = {
  backgroundColor: COLORS.panel,
  border: `1px solid ${COLORS.border}`,
  borderRadius: '24px',
  padding: '25px',
  boxShadow: '0 10px 30px rgba(0,0,0,0.5)',
  boxSizing: 'border-box'
};

const btnStyle = (active) => ({
  flex: 1,
  padding: '20px',
  borderRadius: '16px',
  cursor: 'pointer',
  fontSize: '15px',
  fontWeight: 'bold',
  letterSpacing: '1px',
  transition: 'all 0.2s ease',
  border: active ? `3px solid ${COLORS.white}` : `1px solid ${COLORS.border}`,
  backgroundColor: active ? COLORS.cyan : 'transparent',
  color: active ? COLORS.bg : COLORS.white,
  boxShadow: active ? `0 0 25px ${COLORS.cyan}66` : 'none'
});

export default App;