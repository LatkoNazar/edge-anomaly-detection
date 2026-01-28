import React, { useEffect, useRef } from 'react';
import { useInspectionStream } from './hooks/useWebSocket';

const COLORS = {
  bg: '#021024',
  card: '#052659',
  accent: '#5483B3',
  white: '#FFFFFF',
  anomaly: '#FF3B3B',
  ok: '#00FF88',
  textDim: '#7DA0CA'
};

function App() {
  // Use 127.0.0.1 for local Windows stability
  const { data, sendMessage } = useInspectionStream('ws://127.0.0.1:8000/ws/stream');
  const canvasRef = useRef(null);

  const detections = data?.detections || [];
  const isAnomaly = detections.length > 0;
  const currentMode = data?.metrics.mode || '---';

  useEffect(() => {
    if (!data || !canvasRef.current) return;
    const ctx = canvasRef.current.getContext('2d');
    const image = new Image();
    image.src = `data:image/jpeg;base64,${data.image}`;

    image.onload = () => {
      ctx.drawImage(image, 0, 0, 640, 480);
      detections.forEach(det => {
        ctx.strokeStyle = COLORS.anomaly;
        ctx.lineWidth = 6;
        ctx.strokeRect(...det.bbox);

        ctx.fillStyle = COLORS.anomaly;
        ctx.font = 'bold 18px Arial';
        ctx.fillText("ANOMALY", det.bbox[0], det.bbox[1] - 8);
      });
    };
  }, [data, detections]);

  return (
    <div style={{
      backgroundColor: COLORS.bg,
      color: COLORS.white,
      width: '100vw',
      height: '100vh',
      padding: '20px',
      display: 'flex',
      flexDirection: 'column',
      overflow: 'hidden'
    }}>

      {/* HEADER SECTION - FIXED HEIGHT */}
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        borderBottom: `3px solid ${COLORS.accent}`,
        paddingBottom: '10px',
        marginBottom: '15px',
        height: '70px'
      }}>
        <div>
          <h1 style={{ margin: 0, fontSize: '26px', letterSpacing: '1px' }}>EDGE ANOMALY INSPECTION</h1>
          <div style={{ fontSize: '14px', color: COLORS.textDim }}>GlobalLogic ML Week • Production Monitoring</div>
        </div>

        <div style={{ textAlign: 'right' }}>
          <div style={{
            fontSize: '22px',
            fontWeight: 'bold',
            color: isAnomaly ? COLORS.anomaly : COLORS.ok
          }}>
            {isAnomaly ? '● ANOMALY DETECTED' : '● SYSTEM CLEAR'}
          </div>
        </div>
      </div>

      {/* MAIN CONTENT AREA - FLEX FILL */}
      <div style={{ display: 'flex', gap: '20px', flex: 1, minHeight: 0 }}>

        {/* LEFT COLUMN: CAMERA & CONTROLS */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '15px', width: '640px' }}>
          <div style={{
            backgroundColor: COLORS.card,
            padding: '10px',
            borderRadius: '12px',
            border: `3px solid ${isAnomaly ? COLORS.anomaly : COLORS.accent}`
          }}>
            <canvas ref={canvasRef} width="640" height="480" style={{
              borderRadius: '6px',
              display: 'block',
              width: '100%',
              height: 'auto'
            }} />
          </div>

          <div style={{ display: 'flex', gap: '15px' }}>
            <button onClick={() => sendMessage('FP32')} style={btnStyle(currentMode === 'FP32')}>BASELINE (FP32)</button>
            <button onClick={() => sendMessage('INT8')} style={btnStyle(currentMode === 'INT8')}>OPTIMIZED (INT8)</button>
          </div>
        </div>

        {/* RIGHT COLUMN: ANALYTICS */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '15px', minHeight: 0 }}>

          <div style={{
            ...cardStyle,
            textAlign: 'center',
            backgroundColor: isAnomaly ? 'rgba(255, 59, 59, 0.15)' : COLORS.card,
            borderColor: isAnomaly ? COLORS.anomaly : COLORS.accent
          }}>
            <div style={{ fontSize: '14px', color: COLORS.textDim, fontWeight: 'bold' }}>QUALITY DECISION</div>
            <div style={{ fontSize: '48px', fontWeight: 'bold', color: isAnomaly ? COLORS.anomaly : COLORS.ok }}>
              {isAnomaly ? `REJECT (${detections.length})` : 'PASS'}
            </div>
          </div>

          <div style={cardStyle}>
            <div style={{ fontSize: '14px', color: COLORS.textDim, fontWeight: 'bold' }}>INFERENCE LATENCY</div>
            <div style={{ fontSize: '70px', fontWeight: 'bold', lineHeight: '1' }}>
              {data?.metrics.latency.toFixed(1)}<span style={{ fontSize: '24px', color: COLORS.accent }}>ms</span>
            </div>
          </div>

          <div style={cardStyle}>
            <div style={{ fontSize: '14px', color: COLORS.textDim, fontWeight: 'bold', marginBottom: '15px' }}>RESOURCE LOAD</div>
            <ProgressBar label="CPU" val={data?.metrics.cpu} />
            <ProgressBar label="GPU" val={data?.metrics.gpu} />
            <ProgressBar label="RAM" val={data?.metrics.ram} />
          </div>

          <div style={{ ...cardStyle, flex: 1, overflow: 'hidden' }}>
            <div style={{ fontSize: '12px', fontWeight: 'bold', borderBottom: `1px solid ${COLORS.accent}`, paddingBottom: '5px', marginBottom: '8px' }}>SYSTEM EVENT LOG</div>
            <div style={{ fontSize: '14px', fontFamily: 'monospace' }}>
              <div style={{ color: isAnomaly ? COLORS.anomaly : COLORS.ok }}>
                [{new Date().toLocaleTimeString()}] {isAnomaly ? `WARNING: ${detections.length} anomalies found` : 'Scan stable - No anomalies'}
              </div>
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}

const ProgressBar = ({ label, val }) => (
  <div style={{ display: 'flex', alignItems: 'center', gap: '15px', marginBottom: '10px' }}>
    <span style={{ width: '40px', fontSize: '13px', fontWeight: 'bold', color: COLORS.textDim }}>{label}</span>
    <div style={{ flex: 1, height: '12px', background: 'rgba(0,0,0,0.4)', borderRadius: '6px', border: `1px solid ${COLORS.accent}`, overflow: 'hidden' }}>
      <div style={{ width: `${val || 0}%`, height: '100%', background: COLORS.white, transition: 'width 0.4s' }} />
    </div>
    <span style={{ fontSize: '13px', width: '40px', textAlign: 'right', fontWeight: 'bold' }}>{val || 0}%</span>
  </div>
);

const cardStyle = { backgroundColor: COLORS.card, padding: '18px', borderRadius: '12px', border: `2px solid ${COLORS.accent}` };

const btnStyle = (active) => ({
  flex: 1, padding: '18px', fontSize: '16px', fontWeight: 'bold', cursor: 'pointer', borderRadius: '10px',
  border: active ? `4px solid ${COLORS.white}` : `1px solid ${COLORS.accent}`,
  backgroundColor: active ? COLORS.accent : 'transparent', color: COLORS.white,
});

export default App;