import { useMemo } from 'react';
import type { TrackData } from '../sim/types';
import type { SensorSnapshot } from '../rl/observations';

interface TrackMinimapProps {
  track: TrackData;
  carX: number;
  carZ: number;
  carYaw: number;
  sensors: SensorSnapshot | null;
  trajectory?: Array<{ x: number; z: number }>;
  ghostPose?: { x: number; z: number; yaw: number; color?: string } | null;
}

export function TrackMinimap({
  track,
  carX,
  carZ,
  carYaw,
  sensors,
  trajectory,
  ghostPose,
}: TrackMinimapProps) {
  const layout = useMemo(() => {
    const pad = 28;
    const minX = track.bounds.minX - pad;
    const maxX = track.bounds.maxX + pad;
    const minZ = track.bounds.minZ - pad;
    const maxZ = track.bounds.maxZ + pad;
    const spanX = Math.max(10, maxX - minX);
    const spanZ = Math.max(10, maxZ - minZ);
    const size = 148;
    const scale = (size - 16) / Math.max(spanX, spanZ);
    const offX = (size - spanX * scale) * 0.5;
    const offY = (size - spanZ * scale) * 0.5;

    const toSvg = (x: number, z: number) => ({
      x: offX + (x - minX) * scale,
      y: offY + (z - minZ) * scale,
    });

    const pts: string[] = [];
    for (let i = 0; i < track.samples.length; i += 3) {
      const p = toSvg(track.samples[i].x, track.samples[i].z);
      pts.push(`${p.x.toFixed(1)},${p.y.toFixed(1)}`);
    }
    const last = track.samples[track.samples.length - 1];
    const lp = toSvg(last.x, last.z);
    pts.push(`${lp.x.toFixed(1)},${lp.y.toFixed(1)}`);

    const checkpoints = track.checkpoints.map((c) => toSvg(c.x, c.z));
    const finish = toSvg(track.finishGate.x, track.finishGate.z);

    return { size, toSvg, trackPolyline: pts.join(' '), checkpoints, finish };
  }, [track]);

  const carSvg = layout.toSvg(carX, carZ);
  const deg = (-carYaw * 180) / Math.PI;

  const trajPoints = useMemo(() => {
    if (!trajectory || trajectory.length < 2) return '';
    return trajectory
      .filter((_, i) => i % 2 === 0)
      .map((p) => {
        const pt = layout.toSvg(p.x, p.z);
        return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
      })
      .join(' ');
  }, [trajectory, layout]);

  return (
    <div
      className="rounded-lg bg-slate-950/90 border border-slate-700/75 p-2 shadow-lg pointer-events-none"
      data-testid="track-minimap"
    >
      <svg
        width={layout.size}
        height={layout.size}
        viewBox={`0 0 ${layout.size} ${layout.size}`}
        className="block"
        aria-label="Track and RL sensor minimap"
      >
        {/* Track roadbed */}
        <polyline
          points={layout.trackPolyline}
          fill="none"
          stroke="#334155"
          strokeWidth="6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <polyline
          points={layout.trackPolyline}
          fill="none"
          stroke="#64748b"
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {/* Best RL trajectory */}
        {trajPoints && (
          <polyline
            points={trajPoints}
            fill="none"
            stroke="#06b6d4"
            strokeWidth="1.4"
            strokeOpacity="0.85"
            strokeDasharray="3 2"
          />
        )}

        {/* Checkpoints */}
        {layout.checkpoints.map((cp, i) => (
          <circle key={i} cx={cp.x} cy={cp.y} r="2.2" fill="#f59e0b" />
        ))}

        {/* Finish */}
        <circle
          cx={layout.finish.x}
          cy={layout.finish.y}
          r="3.2"
          fill="#10b981"
          stroke="#020617"
          strokeWidth="1"
        />

        {/* Direct next checkpoint gate vector (Open-Line target) */}
        {sensors?.nextGatePoint && (() => {
          const gp = layout.toSvg(sensors.nextGatePoint.x, sensors.nextGatePoint.z);
          return (
            <g>
              <line
                x1={carSvg.x}
                y1={carSvg.y}
                x2={gp.x}
                y2={gp.y}
                stroke="#f59e0b"
                strokeWidth="1.2"
                strokeOpacity="0.7"
                strokeDasharray="2.5 2.5"
              />
              <circle cx={gp.x} cy={gp.y} r="3" fill="none" stroke="#f59e0b" strokeWidth="1.2" />
            </g>
          );
        })()}

        {/* RL Lookahead sensor rays */}
        {sensors?.lookaheadPoints.map((lp, i) => {
          const p = layout.toSvg(lp.x, lp.z);
          return (
            <g key={i}>
              <line
                x1={carSvg.x}
                y1={carSvg.y}
                x2={p.x}
                y2={p.y}
                stroke="#06b6d4"
                strokeWidth="1"
                strokeOpacity="0.65"
              />
              <circle cx={p.x} cy={p.y} r="2" fill="#22d3ee" />
            </g>
          );
        })}

        {/* Human WR Ghost marker */}
        {ghostPose && (() => {
          const gSvg = layout.toSvg(ghostPose.x, ghostPose.z);
          const gDeg = (-ghostPose.yaw * 180) / Math.PI;
          const gColor = ghostPose.color || '#10B981';
          return (
            <g
              transform={`translate(${gSvg.x.toFixed(1)}, ${gSvg.y.toFixed(1)}) rotate(${gDeg.toFixed(1)})`}
              opacity="0.92"
            >
              <polygon
                points="0,-5 3.6,4 0,2.2 -3.6,4"
                fill={gColor}
                stroke="#020617"
                strokeWidth="0.9"
              />
            </g>
          );
        })()}

        {/* Car heading arrow */}
        <g transform={`translate(${carSvg.x.toFixed(1)}, ${carSvg.y.toFixed(1)}) rotate(${deg.toFixed(1)})`}>
          <polygon points="0,-5.5 4,4.5 0,2.5 -4,4.5" fill="#f59e0b" stroke="#020617" strokeWidth="1" />
        </g>
      </svg>
    </div>
  );
}
