"""Automated Compliance Test for Mock 8080 Server verifying ALL 8 `homing.py` / v2 Invariants."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import requests
import websocket

ROOT = Path(__file__).resolve().parents[1]
PORT = 18088
BASE = f"http://127.0.0.1:{PORT}"


def run_all_checks() -> None:
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "interfaces" / "mock_8080_server.py"), "--port", str(PORT), "--mode", "mock"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait for health ready
        for _ in range(60):
            try:
                r = requests.get(f"{BASE}/api/health", timeout=0.5)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Mock 8080 server failed to start!")

        sid = f"d1_{uuid.uuid4().hex}"
        hdrs = {"Content-Type": "application/json", "X-Session-Id": sid}

        # --- Invariant 1 & 2: Exact Console.check() startup assertions ---
        st = requests.get(f"{BASE}/api/status", headers=hdrs).json()
        tel = st["telemetry"]
        cal = st["calib"]
        assert tel["state"] == "IDLE", tel["state"]
        assert tel["mode"] == "mock", tel["mode"]
        assert tel["safety"]["estop_latched"] is False
        assert tel["gimbal"]["moving"] is False and tel["gimbal"]["s2_commanded"] == 45
        assert all(tel["hardware"][k] is True for k in ("usrp_ready", "chassis_ready", "gimbal_ready"))
        assert tel["rf"]["antenna_port"] == "RX2"
        ch = tel["chassis"]
        assert ch["vx"] == 0 and ch["vy"] == 0 and ch["vz"] == 0 and ch["turn_active"] is False
        assert ch["imu_age_ms"] is not None and ch["imu_age_ms"] <= 200
        assert abs(ch["gyro_z_rad_s"]) <= 0.12 and math.isfinite(ch["heading_offset_deg"])
        assert (cal["s1_ref"], cal["deg_per_unit_cw"], cal["rf_a_at_ref_deg_cw"]) == (97, -1.5, 0.0)
        assert (cal["s1_safe_min"], cal["s1_safe_max"]) == (0, 180)
        print("[PASS] Invariants 1 & 2: Console.check() startup assertions & mode=='mock'")

        # --- WebSocket connect & snapshot seq=1 ---
        ws = websocket.create_connection(
            f"ws://127.0.0.1:{PORT}/ws?session_id={sid}",
            origin=f"http://127.0.0.1:{PORT}",
            timeout=2.0,
        )
        snap = json.loads(ws.recv())
        assert snap["v"] == 2 and snap["type"] == "snapshot" and snap["seq"] == 1
        assert snap["sweep_id"] is None

        # Claim control + test duplicate X-Request-Id -> 409
        dedup_hdrs = dict(hdrs, **{"X-Request-Id": "req_dup_test_1"})
        r1 = requests.post(f"{BASE}/api/control/claim", headers=dedup_hdrs, json={"force": True})
        assert r1.status_code == 200 and r1.json()["control_owned"] is True
        r2 = requests.post(f"{BASE}/api/control/claim", headers=dedup_hdrs, json={"force": True})
        assert r2.status_code == 409 and r2.json()["error"]["code"] == "DUPLICATE_REQUEST"
        print("[PASS] Control claim, WS snapshot seq=1, and X-Request-Id 409 dedup")

        # --- Invariant 3 & 7: Start monitor (HTTP 202), exact 216-bin freqs_mhz, sweep_id on EVERY WS frame ---
        r_sw = requests.post(
            f"{BASE}/api/sweep/start",
            headers=hdrs,
            json={
                "mode": "monitor",
                "sample_rate_hz": 10000000,
                "gain_db": 40,
                "gain_b_db": 40,
                "bands": [{"id": "d1", "label": "D1 3GHz", "center_hz": 3000000000}],
            },
        )
        assert r_sw.status_code == 202
        sw_id = r_sw.json()["sweep_id"]

        # Command gimbal to S1=180 (fast_aim=True), then preempt mid-way toward S1=0, while driving + turning!
        r_g1 = requests.post(f"{BASE}/api/gimbal/set", headers=hdrs, json={"s1": 180, "smooth": True, "fast_aim": True})
        assert r_g1.status_code == 200

        # Drive forward + turn CCW (vz=+0.6 rad/s) for 0.8s, refreshing heartbeat every 150ms
        got_cfg = False
        spec_frames = []
        telem_frames = []
        prev_seq = snap["seq"]
        t_start = time.monotonic()
        preempted = False
        last_drive = 0.0

        while time.monotonic() - t_start < 1.2:
            now_m = time.monotonic()
            if now_m - last_drive > 0.14:
                requests.post(f"{BASE}/api/chassis/drive", headers=hdrs, json={"vx": 0.30, "vy": 0.0, "vz": 0.60, "ttl_ms": 320})
                last_drive = now_m
            if (not preempted) and (now_m - t_start > 0.35):
                # Invariant 6: Preempt ongoing smooth gimbal move immediately toward S1=20!
                requests.post(f"{BASE}/api/gimbal/set", headers=hdrs, json={"s1": 20, "smooth": True, "fast_aim": True})
                preempted = True

            msg = json.loads(ws.recv())
            assert msg["seq"] == prev_seq + 1
            prev_seq = msg["seq"]
            # Invariant 3: EVERY active WS message (including telemetry!) carries sweep_id == sw_id
            assert msg["sweep_id"] == sw_id, f"Missing sweep_id on {msg['type']}: {msg.get('sweep_id')}"

            if msg["type"] == "spectrum_config":
                got_cfg = True
                freqs = msg["data"]["freqs_mhz"]
                assert len(freqs) == 216 and len(msg["data"]["ppi_freqs_mhz"]) == 108
                assert abs(freqs[0] - 2995.78125) < 1e-6 and abs(freqs[-1] - 3004.1796875) < 1e-6
            elif msg["type"] == "spectrum_frame":
                spec_frames.append(msg["data"])
            elif msg["type"] == "telemetry":
                telem_frames.append((time.monotonic(), msg["data"]))

        assert got_cfg, "Never received spectrum_config"
        assert len(spec_frames) >= 10, f"Expected ~12 Hz spectrum frames, got {len(spec_frames)}"
        assert len(telem_frames) >= 12, f"Expected ~15 Hz telemetry frames, got {len(telem_frames)}"

        # --- Invariant 4: heading_offset_deg MUST stay constant during chassis/drive, while gyro_z != 0! ---
        headings = [t_d["chassis"]["heading_offset_deg"] for _, t_d in telem_frames]
        gyros = [t_d["chassis"]["gyro_z_rad_s"] for _, t_d in telem_frames]
        assert all(abs(h - headings[0]) < 1e-6 for h in headings), f"heading_offset_deg drifted during drive: {headings[:5]}"
        assert max(gyros) > 0.3, f"gyro_z_rad_s did not reflect CCW turn: {max(gyros)}"
        # Verify az_deg changed smoothly during sweep & preemption (didn't jump straight to target)
        azs = [f["az_deg"] for f in spec_frames]
        assert len(set(azs)) >= 6, f"az_deg did not step smoothly: {azs}"
        print(f"[PASS] Invariants 3, 4 & 6: sweep_id on all WS frames, const heading_offset, smooth preemptive gimbal ({len(spec_frames)} RF frames, {len(telem_frames)} telem frames)")

        # --- Invariant 5: speed_report & encoder_report monotonic clock age < 0.18s & wheel tick growth ---
        enc_first = np.asarray(telem_frames[0][1]["chassis"]["encoder_report"]["values"])
        enc_last = np.asarray(telem_frames[-1][1]["chassis"]["encoder_report"]["values"])
        for recv_m, td in telem_frames:
            sp = td["chassis"]["speed_report"]
            en = td["chassis"]["encoder_report"]
            assert len(sp["values"]) == 3 and len(en["values"]) == 4
            assert 0.0 <= recv_m - sp["stamp"] < 0.18
            assert 0.0 <= recv_m - en["stamp"] < 0.18
        assert np.sum(np.abs(enc_last - enc_first)) > 500, f"Encoders did not advance enough: {enc_first} -> {enc_last}"
        print(f"[PASS] Invariant 5: CLOCK_MONOTONIC speed/encoder reports fresh (<0.18s) & ticks advanced {enc_first.tolist()} -> {enc_last.tolist()}")

        # --- Invariant 7: 216-bin PSD format, 0.1 dB quantization & signal/ref contrast ---
        f0 = spec_frames[-1]
        assert len(f0["psd_db"]) == 216 and len(f0["psd_b_db"]) == 216
        assert all(abs(x * 10.0 - round(x * 10.0)) < 1e-5 for x in f0["psd_db"][:20])
        print(f"[PASS] Invariant 7: 216-bin dual PSD quantized to 0.1 dB (peak_a={f0['peak_db']} dB, nf_a={f0['noise_floor_db']} dB)")

        # --- Invariant 8: Watchdog auto-stop after ttl_ms (320 ms) ---
        time.sleep(0.50)
        st_wd = requests.get(f"{BASE}/api/status", headers=hdrs).json()["telemetry"]
        assert st_wd["safety"]["stop_status"] == "watchdog_stopped", st_wd["safety"]["stop_status"]
        assert abs(st_wd["chassis"]["vx"]) < 0.02
        print("[PASS] Invariant 8: Drive heartbeat watchdog auto-stopped chassis after 320 ms")

        # --- Auxiliary LiDAR endpoint check (cleanly separated from 8080 telemetry) ---
        assert "lidar" not in st_wd
        lid = requests.get(f"{BASE}/api/sim/lidar").json()
        assert lid["num_rays"] == 360 and len(lid["ranges_m"]) == 360
        print("[PASS] Auxiliary /api/sim/lidar returns 360-ray RPLIDAR scan without polluting 8080 telemetry")

        # --- WS disconnect auto-cleanup check ---
        ws.close()
        time.sleep(0.15)
        st_after = requests.get(f"{BASE}/api/status").json()["telemetry"]
        assert st_after["safety"]["owner_session_id"] is None
        assert st_after["state"] == "IDLE"
        print("[PASS] WS disconnect automatically released control lease and stopped active monitor")
        print("\nALL 8 MOCK-8080 PROTOCOL INVARIANTS PASSED 100%!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    run_all_checks()
