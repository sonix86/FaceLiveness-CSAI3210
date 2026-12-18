"""Regression tests for photo rejection without private participant images."""

import unittest

import cv2
import numpy as np

from liveness.camera import FaceCrop
from liveness.face_observations import FaceObservation
from liveness.planar_motion import moves_as_plane
from liveness.presentation_context import (
    PresentationEvidence, Surface, associate_surfaces, has_presentation_border,
)
from liveness.temporal import TemporalLiveness


def face(box=(100, 100, 180, 220), profile=False, value=100):
    return FaceCrop(np.full((160, 160, 3), value, np.uint8), box, box, 1.0, profile)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.box = (150, 130, 220, 230)
        self.outline = np.float32([[90, 60], [280, 60], [280, 350], [90, 350]])
        self.phone = Surface((80, 20, 290, 370), "screen", .8)

    def test_face_inside_phone(self):
        self.assertTrue(associate_surfaces([self.box], [self.outline], [self.phone])[0].confirmed)

    def test_phone_beside_live_person(self):
        other = (330, 130, 400, 230)
        results = associate_surfaces([self.box, other], [self.outline], [self.phone])
        self.assertTrue(results[0].confirmed)
        self.assertFalse(results[1].confirmed)

    def test_rectangle_alone_is_not_confirmed(self):
        result = associate_surfaces([self.box], [self.outline], [])[0]
        self.assertTrue(result.border)
        self.assertFalse(result.confirmed)

    def test_partial_face_overlap_is_not_containment(self):
        self.assertFalse(associate_surfaces([(240, 130, 310, 230)],
                                           [self.outline], [self.phone])[0].confirmed)

    def test_unrelated_device_does_not_validate_window(self):
        phone = Surface((300, 40, 420, 300), "screen", .99)
        self.assertFalse(associate_surfaces([self.box], [self.outline], [phone])[0].confirmed)

    def test_large_clipped_screen_is_found(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        cv2.rectangle(frame, (90, 60), (350, 600), (235, 235, 235), -1)
        cv2.ellipse(frame, (210, 230), (40, 55), 0, 0, 360, (80, 100, 130), -1)
        self.assertEqual(has_presentation_border(frame, [(170, 175, 250, 285)]), [True])

    def test_entire_frame_is_not_a_border(self):
        self.assertEqual(has_presentation_border(np.full((480, 640, 3), 230, np.uint8),
                                                 [self.box]), [False])


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.temporal = TemporalLiveness(.60)
        self.face = face()
        self.observation = FaceObservation(pose=(0., 0.), motion_shape=(.3, .3, .02))

    def update(self, time, evidence=PresentationEvidence(), score=.95, observation=None, item=None):
        return self.temporal.update([item or self.face], [score],
                                    [observation or self.observation], [evidence], time)[0]

    def test_high_cnn_score_does_not_override_visible_photo(self):
        evidence = PresentationEvidence(True, "screen")
        self.assertEqual(self.update(0, evidence).label, "CHECKING")
        result = self.update(.3, evidence)
        self.assertEqual(result.label, "FAKE")
        self.assertIsNone(result.score)  # raw CNN score is not a fused probability

    def test_live_person_is_not_required_to_move(self):
        self.update(0)
        self.assertEqual(self.update(.3).label, "REAL")

    def test_window_outline_does_not_force_fake(self):
        evidence = PresentationEvidence(True)
        self.update(0, evidence)
        self.assertEqual(self.update(.3, evidence).label, "REAL")

    def test_screen_immediately_cancels_previous_real(self):
        self.update(0)
        self.assertEqual(self.update(.3).label, "REAL")
        self.assertEqual(self.update(.6, PresentationEvidence(True, "screen")).label, "CHECKING")
        self.assertEqual(self.update(.9, PresentationEvidence(True, "screen")).label, "FAKE")

    def test_screen_with_blink_or_replay_remains_fake(self):
        evidence = PresentationEvidence(True, "screen")
        self.update(0, evidence)
        blink = FaceObservation(pose=(0., 0.), motion_shape=(.10, .10, .02))
        self.assertEqual(self.update(.3, evidence, observation=blink).label, "FAKE")

    def test_short_boundary_dropout_does_not_flash_real(self):
        evidence = PresentationEvidence(True, "screen")
        self.update(0, evidence)
        self.update(.3, evidence)
        self.assertEqual(self.update(.6).label, "FAKE")
        self.update(1.0)
        self.assertEqual(self.update(1.3).label, "REAL")

    def test_disappearance_clears_track(self):
        evidence = PresentationEvidence(True, "screen")
        self.update(0, evidence)
        self.update(.3, evidence)
        self.temporal.update([], [], [], [], .4)
        self.update(.5)
        self.assertEqual(self.update(.8).label, "REAL")

    def test_multiple_people_have_independent_decisions(self):
        faces = [self.face, face((310, 100, 390, 220))]
        evidence = [PresentationEvidence(True, "screen"), PresentationEvidence()]
        for now in (0., .3):
            result = self.temporal.update(faces, [.99, .90], [self.observation] * 2, evidence, now)
        self.assertEqual([item.label for item in result], ["FAKE", "REAL"])

    def test_profile_continuity_is_preserved(self):
        self.update(0, score=.70)
        self.update(.3, score=.70)
        turn = FaceObservation(pose=(30., 0.), motion_shape=(.3, .3, .02))
        self.assertEqual(self.update(.6, score=.55, observation=turn, item=face(profile=True)).label, "REAL")

    def test_tiny_face_stays_uncertain(self):
        self.assertEqual(self.update(0, item=face((100, 100, 125, 135))).label, "UNCERTAIN")

    def test_slow_inference_can_confirm_screen(self):
        evidence = PresentationEvidence(True, "screen")
        self.update(0, evidence)
        self.assertEqual(self.update(1.2, evidence).label, "FAKE")

    def test_slow_inference_can_confirm_live_person(self):
        self.update(0)
        self.assertEqual(self.update(1.2).label, "REAL")

    def test_long_capture_pause_resets_history(self):
        evidence = PresentationEvidence(True, "screen")
        self.update(0, evidence)
        self.assertEqual(self.update(3., evidence).label, "CHECKING")


class PlaneTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.gray = cv2.GaussianBlur(rng.integers(0, 256, (480, 640), np.uint8), (3, 3), 0)
        self.box = (240, 160, 360, 320)

    def test_shifted_photograph_is_planar(self):
        moved = cv2.warpAffine(self.gray, np.float32([[1, 0, 4], [0, 1, 3]]), (640, 480))
        self.assertTrue(moves_as_plane(self.gray, moved, self.box))

    def test_motionless_face_is_not_called_planar(self):
        self.assertFalse(moves_as_plane(self.gray, self.gray, self.box))

    def test_face_moving_independently_of_frame_is_not_planar(self):
        moved = self.gray.copy()
        transformed = cv2.warpAffine(self.gray, np.float32([[1, 0, 5], [0, 1, 0]]), (640, 480))
        moved[160:320, 240:360] = transformed[160:320, 240:360]
        self.assertFalse(moves_as_plane(self.gray, moved, self.box))

    def test_missing_texture_provides_no_evidence(self):
        blank = np.full_like(self.gray, 128)
        self.assertFalse(moves_as_plane(blank, blank, self.box))

    def test_moving_print_is_rejected_by_pipeline(self):
        temporal = TemporalLiveness(.6)
        for index in range(4):
            dx, dy = 4 * index, 3 * index
            gray = cv2.warpAffine(self.gray, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 480))
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            box = (240 + dx, 160 + dy, 360 + dx, 320 + dy)
            item = FaceCrop(frame[160 + dy:320 + dy, 240 + dx:360 + dx], box, box)
            result = temporal.update([item], [.95], [FaceObservation()],
                                     [PresentationEvidence(True)], index * .25, frame)[0]
        self.assertEqual(result.label, "FAKE")
        self.assertEqual(result.detail, "Face moves with flat image")

    def test_global_motion_without_surface_does_not_change_live_score(self):
        temporal = TemporalLiveness(.6)
        for index in range(4):
            dx, dy = 4 * index, 3 * index
            gray = cv2.warpAffine(self.gray, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 480))
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            box = (240 + dx, 160 + dy, 360 + dx, 320 + dy)
            item = FaceCrop(frame[160 + dy:320 + dy, 240 + dx:360 + dx], box, box)
            result = temporal.update([item], [.95], [FaceObservation()],
                                     [PresentationEvidence()], index * .25, frame)[0]
        self.assertEqual(result.label, "REAL")


if __name__ == "__main__":
    unittest.main()
