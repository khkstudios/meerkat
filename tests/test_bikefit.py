"""Model-free tests for the bike fit geometry, on a synthetic rider with known joint angles."""
import math
import unittest

import numpy as np

from meerkat.bikefit import (ALIGN_TOL, J, HeightGuide, PoseTrack, analyse_frontal, analyse_side, find_hold,
                             framing_hint, height_error, joint_angle, near_leg, report_md, smooth)

FPS, THIGH, SHIN, R = 30.0, 260.0, 260.0, 86.0  # px; R = crank radius (172.5 mm crank -> 2 mm/px)


def knee_ik(hip, ankle, forward):
    d = np.linalg.norm(ankle - hip)
    a = (THIGH ** 2 - SHIN ** 2 + d ** 2) / (2 * d)
    h = math.sqrt(max(THIGH ** 2 - a ** 2, 0))
    u = (ankle - hip) / d
    base, perp = hip + a * u, np.array([-u[1], u[0]])
    k1, k2 = base + h * perp, base - h * perp
    return k1 if (k1[0] - k2[0]) * forward > 0 else k2  # knee points forwards


def leg_at(theta, hip, bb, forward):
    """Joints for crank angle theta (deg, 0 = 12 o'clock, 90 = forward)."""
    t = math.radians(theta)
    pedal = bb + np.array([forward * R * math.sin(t), -R * math.cos(t)])
    ankle = pedal + (-forward * 15, -40)
    heel, toe = pedal + (-forward * 45, -15), pedal + (forward * 55, 0)
    return dict(hip=hip, knee=knee_ik(hip, ankle, forward), ankle=ankle, heel=heel, toe=toe)


def side_rider(view="left", forward=1, rpm=80, spin_s=12, hold_s=3, hold_theta=180.0):
    hip = np.array([640.0, 200.0])
    bb = hip + (forward * 100, 440)
    step = 360 * rpm / 60 / FPS
    spin_n = int(spin_s * FPS)
    spin_n += int(((hold_theta - spin_n * step) % 360) / step)  # pedal round to the hold position
    T = spin_n + int(hold_s * FPS)
    pts = np.full((T, 33, 2), np.nan)
    truth = []
    far = "right" if view == "left" else "left"
    for i in range(T):
        th = (step * i) % 360 if i < spin_n else hold_theta
        near_j, far_j = leg_at(th, hip, bb, forward), leg_at(th + 180, hip, bb, forward)
        for k, p in near_j.items():
            pts[i, J[view][k]] = p
        for k, p in far_j.items():
            pts[i, J[far][k]] = p + (0, 2)
        sh = hip + (forward * 230, -170)
        for s in (view, far):
            pts[i, J[s]["shoulder"]] = sh
            pts[i, J[s]["elbow"]] = sh + (forward * 120, 110)
            pts[i, J[s]["wrist"]] = sh + (forward * 230, 120)
        truth.append(joint_angle(near_j["hip"], near_j["knee"], near_j["ankle"]))
    return PoseTrack(pts, np.ones((T, 33)), FPS, (1280, 720)), np.array(truth)


class TestGeometry(unittest.TestCase):
    def test_joint_angle(self):
        self.assertAlmostEqual(float(joint_angle(np.array([1.0, 0]), np.zeros(2), np.array([0, 1.0]))), 90)
        self.assertAlmostEqual(float(joint_angle(np.array([1.0, 0]), np.zeros(2), np.array([-1.0, 0]))), 180, 3)

    def test_smooth_keeps_gaps_peaks_and_has_no_lag(self):
        t = np.arange(300) / FPS
        x = np.sin(2 * np.pi * 100 / 60 * t)[:, None]  # 100 rpm
        x[50:55] = np.nan
        noisy = x + np.random.default_rng(0).normal(0, 0.02, x.shape)
        y = smooth(noisy, FPS)
        self.assertTrue(np.isnan(y[50:55]).all())
        self.assertLess(np.nanmax(np.abs(y - x)), 0.06)          # no lag, no flattening
        self.assertGreater(np.nanmax(y), 0.97)
        self.assertLess(np.nanstd(y - x), np.nanstd(noisy - x))  # and less jitter

    def test_find_hold(self):
        speed = np.r_[np.full(60, 3.0), np.full(45, 0.05), np.full(30, 3.0)]
        a, b = find_hold(speed, FPS)
        self.assertTrue(60 <= a < 70 and 95 < b <= 105)
        self.assertIsNone(find_hold(np.full(100, 3.0), FPS))

    def test_leg_label_swaps_are_followed(self):
        tr, _ = side_rider()
        sw = tr.pts.copy()
        for i in (40, 41, 42, 90):  # the model swaps left/right legs for a few frames
            for k in ("hip", "knee", "ankle", "heel", "toe"):
                a, b = J["left"][k], J["right"][k]
                sw[i, [a, b]] = sw[i, [b, a]]
        leg, swaps = near_leg(sw, "left")
        ref, _ = near_leg(tr.pts, "left")
        self.assertEqual(swaps, 4)
        self.assertTrue(np.allclose(leg, ref))


class TestSideView(unittest.TestCase):
    def check(self, view, forward):
        tr, truth = side_rider(view, forward)
        r = analyse_side(tr, view)
        self.assertEqual(r["forward"], forward)
        self.assertAlmostEqual(r["crank"]["radius_px"], R, delta=1.5)
        self.assertAlmostEqual(r["crank"]["aspect"], 1.0, delta=0.05)
        # 12 s at 80 rpm = 16 revolutions -> 15 full strokes between 6 o'clock passes
        self.assertGreaterEqual(r["pedalling"]["strokes"], 14)
        self.assertAlmostEqual(r["pedalling"]["rpm"], 80, delta=2)
        self.assertAlmostEqual(r["pedalling"]["knee_max"], truth[: int(12 * FPS)].max(), delta=1.0)
        self.assertAlmostEqual(r["pedalling"]["knee_min"], truth[: int(12 * FPS)].min(), delta=1.5)
        st = r["static"]
        self.assertIsNotNone(st)
        self.assertAlmostEqual(st["knee"], truth[-1], delta=0.5)
        self.assertAlmostEqual(st["knee_flexion"], 180 - truth[-1], delta=0.5)
        self.assertAlmostEqual(st["crank_deg"], 180, delta=6)
        self.assertGreater(r["pedalling"]["kops_mm"] or 0, -200)
        self.assertFalse([c for c in r["checks"] if "ellipse" in c or "hold" in c])
        return r

    def test_left_view_rider_facing_right(self):
        self.check("left", 1)

    def test_right_view_rider_facing_left(self):
        self.check("right", -1)

    def test_hold_at_wrong_position_is_flagged(self):
        tr, _ = side_rider(hold_theta=0.0)  # camera-side foot at the top
        r = analyse_side(tr, "left")
        self.assertTrue(any("12 o'clock" in c for c in r["checks"]))

    def test_squashed_pedal_path_is_flagged(self):
        tr, _ = side_rider()
        tr.pts[..., 0] = 640 + (tr.pts[..., 0] - 640) * 0.7  # camera turned away from square
        r = analyse_side(tr, "left")
        self.assertTrue(any("ellipse" in c for c in r["checks"]))

    def test_no_hold(self):
        tr, _ = side_rider(hold_s=0)
        r = analyse_side(tr, "left")
        self.assertIsNone(r["static"])
        self.assertTrue(any("No 6 o'clock hold" in c for c in r["checks"]))


def frontal_rider(view="back", rpm=80, s=12, inward_px=5.0, wobble_px=10.0, rock_px=6.0):
    T = int(s * FPS)
    pts = np.full((T, 33, 2), np.nan)
    # from behind the rider's left is on the image left
    xs = {"left": 560.0, "right": 720.0} if view == "back" else {"left": 720.0, "right": 560.0}
    mid = 640.0
    for i in range(T):
        th = 2 * math.pi * rpm / 60 * i / FPS
        for s_, ph in (("left", 0.0), ("right", math.pi)):
            x = xs[s_]
            hip = np.array([x, 300 + (rock_px * math.sin(th) if s_ == "left" else 0)])
            ankle = np.array([x, 650 + R * math.cos(th + ph)])
            tt = 0.5
            line_x = hip[0] + tt * (ankle[0] - hip[0])
            inward = np.sign(mid - x)
            knee = np.array([line_x + inward * (inward_px + wobble_px * math.sin(th + ph)),
                             hip[1] + tt * (ankle[1] - hip[1])])
            pts[i, J[s_]["hip"]], pts[i, J[s_]["knee"]], pts[i, J[s_]["ankle"]] = hip, knee, ankle
            pts[i, J[s_]["shoulder"]] = (x, 0.0)
    return PoseTrack(pts, np.ones((T, 33)), FPS, (1280, 720))


class TestFrontal(unittest.TestCase):
    def test_knee_tracking_in_mm_and_hip_rock(self):
        r = analyse_frontal(frontal_rider(), "back")
        self.assertEqual(r["unit"], "mm")
        self.assertAlmostEqual(r["mm_per_px"], 172.5 / R, delta=0.05)
        mmpp = 172.5 / R
        for s in ("left", "right"):
            self.assertAlmostEqual(r["knees"][s]["inside"], 5 * mmpp, delta=1.5)
            self.assertAlmostEqual(r["knees"][s]["travel"], 2 * 10 * math.sin(math.radians(81)) * mmpp, delta=2.5)
        rock = 2 * math.degrees(math.atan(6 * 0.95 / 160))
        self.assertAlmostEqual(r["pelvis"]["rock"], rock, delta=0.6)

    def test_swapped_labels_corrected(self):
        tr = frontal_rider("front")
        for k in J["left"]:  # model thinks the rider faces away: every left/right label swapped
            a, b = J["left"][k], J["right"][k]
            tr.pts[:, [a, b]] = tr.pts[:, [b, a]]
        r = analyse_frontal(tr, "front")
        self.assertTrue(any("wrong way round" in c for c in r["checks"]))
        self.assertGreater(r["knees"]["left"]["inside"], 0)


class TestHeightGuide(unittest.TestCase):
    @staticmethod
    def pose(leg_mid_y):
        pts = np.full((33, 2), np.nan)
        for s_ in ("left", "right"):
            pts[J[s_]["hip"]] = (600, leg_mid_y - 150)
            pts[J[s_]["ankle"]] = (620, leg_mid_y + 150)
        return pts

    def test_height_error_sign(self):
        self.assertAlmostEqual(height_error(self.pose(360), 720), 0.0)
        self.assertGreater(height_error(self.pose(500), 720), 0)   # leg below centre: camera too high
        self.assertLess(height_error(self.pose(200), 720), 0)      # leg above centre: camera too low
        self.assertIsNone(height_error(np.full((33, 2), np.nan), 720))

    def run_guide(self, errs, dt=1 / 30):
        played = []
        g = HeightGuide(player=played.append, smooth_s=0.0)
        for i, e in enumerate(errs):
            g.update(e, i * dt)
        return g, played

    def test_beeps_say_which_way_and_speed_up(self):
        _, low = self.run_guide([0.3] * 90)    # camera too high -> low beeps
        self.assertTrue(low and set(low) == {"down"})
        _, high = self.run_guide([-0.3] * 90)  # camera too low -> high beeps
        self.assertTrue(set(high) == {"up"})
        _, near = self.run_guide([0.06] * 90)
        self.assertGreater(len(near), len(low))  # closer = faster beeping

    def test_aligned_after_hold(self):
        g, played = self.run_guide([0.2] * 30 + [0.01] * 50)  # 1.7 s in the band: not yet
        self.assertFalse(g.aligned)
        self.assertIn("ok", played)
        g, _ = self.run_guide([0.2] * 30 + [0.01] * 70)       # 2.3 s: aligned
        self.assertTrue(g.aligned)
        g, _ = self.run_guide([0.01] * 40 + [0.2] * 5 + [0.01] * 40)  # wobbled out: timer restarts
        self.assertFalse(g.aligned)

    def test_nobody_in_view_is_silent(self):
        g, played = self.run_guide([None] * 60)
        self.assertEqual(played, [])
        self.assertIn("waiting", g.advice())

    def test_framing_hint(self):
        pts = np.full((33, 2), np.nan)
        self.assertIn("whole body", framing_hint(pts, (1280, 720)))
        for i, (x, y) in zip([0, 11, 12, 23, 24, 27, 28, 29, 30, 31, 32],
                             [(600, 100), (580, 180), (600, 180), (560, 380), (580, 380), (600, 600),
                              (620, 600), (590, 620), (610, 620), (640, 625), (660, 625)]):
            pts[i] = (x, y)
        self.assertIsNone(framing_hint(pts, (1280, 720)))
        pts[0] = (600, 5)
        self.assertIn("further back", framing_hint(pts, (1280, 720)))


class TestReport(unittest.TestCase):
    def test_report_renders(self):
        l_tr, _ = side_rider("left", 1)
        r_tr, _ = side_rider("right", -1)
        res = {"left": analyse_side(l_tr, "left"), "right": analyse_side(r_tr, "right"),
               "back": analyse_frontal(frontal_rider(), "back"), "front": {"error": "no file"}}
        md = report_md(res)
        for s in ("6 o'clock hold", "Pedalling", "Left vs right", "Back view", "Not analysed"):
            self.assertIn(s, md)


if __name__ == "__main__":
    unittest.main()
