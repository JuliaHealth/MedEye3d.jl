#!/usr/bin/env python3
"""
Unit, numerical invariant, 2D phantom, 3D synthetic registration/lineage,
and temporary HDF5 roundtrip tests for `scripts/preprocessing/uot_lesion_tracking.py`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

import h5py
import nibabel as nib
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "preprocessing"))

import uot_lesion_tracking as uot


class TestUOTLesionTracking(unittest.TestCase):
    def test_step7_diaphragm_phantom_verification(self):
        """Verify all quantitative differential, UOT, and Varadhan checks on Step 7 phantom."""
        res = uot.run_diaphragm_phantom_verification(verbose=False)
        self.assertTrue(res["passed"], f"Failed phantom checks: {res['checks']}")

        diag = res["diagnostics"]
        self.assertAlmostEqual(diag["J_interior_50_50"], 0.96, places=4)
        self.assertLess(diag["lap_interior_50_50_mm_inv"], 0.01)
        self.assertGreater(diag["lap_pleura_iso_50_24_mm_inv"], 1.5)
        self.assertLess(diag["lap_pleura_slide_50_24_mm_inv"], 0.70)
        self.assertLess(diag["C_slide_1_1"], 0.55)
        self.assertGreater(diag["C_iso_1_1"], 1.9)

        # Verify exact clinical fate labels
        self.assertEqual(res["sliding_events"]["src"], {"L0_0": "CONT", "L0_1": "SPLIT", "L0_2": "DIS"})
        self.assertEqual(
            res["sliding_events"]["dst"],
            {"T1_0": "CONT", "T1_1": "SPLIT", "T1_2": "SPLIT", "T1_3": "APP"},
        )
        # Naive Euclidean fails on the 26.44 mm diaphragmatic excursion
        self.assertEqual(res["naive_events"]["src"]["L0_0"], "DIS")

        # Verify Formulation 4B Varadhan anisotropic heat-kernel geodesics
        self.assertLess(diag["varadhan_liver_aniso_mm"], 14.0)
        self.assertGreater(diag["varadhan_liver_iso_mm"], 21.0)
        self.assertGreater(diag["varadhan_chest_aniso_mm"], 21.0)
        self.assertGreater(diag["varadhan_pleura_aniso_mm"], diag["varadhan_pleura_iso_mm"] + 4.0)

    def test_3d_anisotropic_affine_laplacian_nullspace_and_structure_tensor(self):
        """Verify Delta(A x + c) == 0 and exact det(I + A) on an anisotropic 3D clinical grid."""
        shape = (18, 22, 24)
        sp_zyx = (3.0, 0.9765625, 0.9765625)
        zz = np.arange(shape[0], dtype=np.float64)[:, None, None] * sp_zyx[0]
        yy = np.arange(shape[1], dtype=np.float64)[None, :, None] * sp_zyx[1]
        xx = np.arange(shape[2], dtype=np.float64)[None, None, :] * sp_zyx[2]

        A = np.array(
            [
                [-0.05, 0.02, -0.01],
                [0.01, 0.04, 0.03],
                [-0.02, -0.01, 0.06],
            ],
            dtype=np.float64,
        )
        c = np.array([18.5, -4.2, 7.1], dtype=np.float64)

        uz = c[0] + A[0, 0] * zz + A[0, 1] * yy + A[0, 2] * xx
        uy = c[1] + A[1, 0] * zz + A[1, 1] * yy + A[1, 2] * xx
        ux = c[2] + A[2, 0] * zz + A[2, 1] * yy + A[2, 2] * xx
        u_mm = np.stack([uz, uy, ux], axis=0)

        # Synthetic fixed image with sharp tissue slab to exercise structure-tensor normal fallback
        fixed_img = np.where(xx >= 11.0, 100.0, -500.0).astype(np.float32)

        kin = uot.compute_kinematics_and_sliding_trust(
            u_mm,
            spacing_mm=sp_zyx,
            fixed_image=fixed_img,
            l_w_mm=4.0,
            beta_L=2.0,
            beta_J=1.0,
        )
        expected_det = float(np.linalg.det(np.eye(3) + A))
        np.testing.assert_allclose(kin.jacobian_det, expected_det, atol=1e-5)
        np.testing.assert_allclose(kin.laplacian_iso_norm, 0.0, atol=1e-6)
        self.assertEqual(kin.normal_source, "structure_tensor")
        self.assertTrue(np.all((kin.tau_slide > 0.0) & (kin.tau_slide <= 1.0)))

    def test_physiological_organ_filtering_invariants(self):
        """Ensure physiological organs are excluded while gallbladder & LN stations are preserved."""
        labels = {
            1: "nvseg_bladder",
            2: "urinary_bladder",
            3: "gallbladder",
            4: "parotid_gland_left",
            5: "submandibular_gland_right",
            6: "Neck_Level_Ib_Submandibular_Left",
            7: "lacrimal_gland_left",
            8: "prostate",
            9: "seminal_vesicle",
        }
        excl = uot.get_physiological_exclusion_ids(labels, is_mri_prostate=False)
        self.assertEqual(excl, {1, 2, 4, 5, 7})

        # MRI 8-zone prostate atlas must never trigger physiological exclusion
        mri_excl = uot.get_physiological_exclusion_ids({5: "Urethra (UR)", 1: "Peripheral Zone (PZ)"}, is_mri_prostate=True)
        self.assertEqual(mri_excl, set())

        # Test whole-lesion removal (>15% bladder) vs boundary clipping (<15% bladder)
        anat = np.zeros((10, 10, 10), dtype=np.uint16)
        anat[2:5, 2:5, 2:5] = 2  # urinary_bladder
        anat[5:9, 2:6, 2:6] = 8  # prostate

        mask = np.zeros((10, 10, 10), dtype=np.int16)
        mask[2:5, 2:5, 2:5] = 1  # 100% inside urinary bladder -> removed completely
        mask[5:9, 2:6, 2:6] = 2  # 64 voxels in prostate
        mask[4, 2:4, 2:4] = 2    # +4 voxels bordering bladder (4/68 = 5.9% < 15%) -> clipped only

        filtered, removed = uot.filter_physiological_lesions(mask, anat, excl, overlap_threshold=0.15)
        self.assertEqual(removed, [1])
        self.assertEqual(int(np.count_nonzero(filtered == 1)), 0)
        self.assertEqual(int(np.count_nonzero(filtered == 2)), 64)
        self.assertEqual(int(np.count_nonzero((filtered == 2) & (anat == 2))), 0)

    def test_log_sinkhorn_stability_and_asymmetric_marginals(self):
        """Verify numerical stability on extreme costs, empty scans, and CT->PET asymmetry."""
        # Empty scans M=0 or N=0
        g_empty_dst = uot.solve_uot_sinkhorn_log(np.array([1.0, 2.0]), np.array([]), np.zeros((2, 0)))
        self.assertEqual(g_empty_dst.shape, (2, 0))
        g_empty_src = uot.solve_uot_sinkhorn_log(np.array([]), np.array([1.0]), np.zeros((0, 1)))
        self.assertEqual(g_empty_src.shape, (0, 1))

        # Extreme costs should not NaN or overflow
        C_ext = np.array([[0.05, 5000.0], [1e4, 0.1]], dtype=np.float64)
        G_ext = uot.solve_uot_sinkhorn_log(np.array([1.0, 1.0]), np.array([1.0, 1.0]), C_ext, lam=2.0, mu=2.0, eps=0.05)
        self.assertTrue(np.all(np.isfinite(G_ext)))
        self.assertGreater(G_ext[0, 0], 0.9)
        self.assertLess(G_ext[0, 1], 1e-12)

        # Asymmetric CT -> PET calibration: lam_CT < mu_PET
        dummy_inst = uot.LesionInstance(
            instance_id="x",
            study_idx=0,
            tp=0,
            modality="CT",
            lesion_node_name="L0",
            segment_int=1,
            cc_idx=1,
            display_name="x",
            voxel_count=100,
            volume_mm3=1000.0,
            radius_mm=6.2,
            mass=1.0,
            centroid_zyx_mm=(10.0, 10.0, 10.0),
            centroid_vox_zyx=(5.0, 5.0, 5.0),
            bbox_zyx=(4, 7, 4, 7, 4, 7),
        )
        lam_ct, mu_pet, _ = uot.calibrate_asymmetric_marginals([dummy_inst, dummy_inst], [dummy_inst], "CT", "PET")
        self.assertLess(lam_ct, mu_pet)

    def test_3d_synthetic_events_registration_backends_and_fugw(self):
        """Test CONT, DIS, APP, SPLIT, MERGE in 3D across hybrid/4a/4b/fugw and torch_svf/sitk."""
        shape = (32, 32, 32)
        sp_zyx = (2.5, 2.5, 2.5)
        zz, yy, xx = np.meshgrid(
            np.arange(shape[0]) * sp_zyx[0],
            np.arange(shape[1]) * sp_zyx[1],
            np.arange(shape[2]) * sp_zyx[2],
            indexing="ij",
        )

        # Smooth background torso-like dome shifted +10 mm along z between TP0 and TP1
        def _make_dome(z_shift: float) -> np.ndarray:
            r2 = ((zz - (38.0 + z_shift)) / 24.0) ** 2 + ((yy - 40.0) / 26.0) ** 2 + ((xx - 40.0) / 26.0) ** 2
            return np.where(r2 <= 1.0, 200.0 * (1.0 - 0.5 * r2), -800.0).astype(np.float32)

        vol0 = _make_dome(0.0)
        vol1 = _make_dome(10.0)

        def _paint_ball(mask: np.ndarray, center_mm, rad_mm: float, val: int):
            d2 = (zz - center_mm[0]) ** 2 + (yy - center_mm[1]) ** 2 + (xx - center_mm[2]) ** 2
            mask[d2 <= rad_mm ** 2] = val

        mask0 = np.zeros(shape, dtype=np.int16)
        # seg 1: persistent lesion shifting +10 mm in z -> CONT
        _paint_ball(mask0, (25.0, 25.0, 25.0), 5.0, 1)
        # seg 2: splitting lesion shifting +10 mm in z -> SPLIT into dst seg 2 & seg 3
        _paint_ball(mask0, (25.0, 55.0, 25.0), 6.0, 2)
        # seg 3 & seg 4: two adjacent nodes shifting +10 mm in z and fusing into dst seg 4 -> MERGE
        _paint_ball(mask0, (42.0, 24.0, 54.0), 4.5, 3)
        _paint_ball(mask0, (42.0, 32.0, 54.0), 4.5, 4)
        # seg 5: disappearing lesion -> DIS
        _paint_ball(mask0, (55.0, 55.0, 55.0), 4.5, 5)

        mask1 = np.zeros(shape, dtype=np.int16)
        _paint_ball(mask1, (35.0, 25.0, 25.0), 5.2, 1)  # CONT target of src 1
        _paint_ball(mask1, (34.0, 51.0, 25.0), 4.5, 2)  # SPLIT daughter 1 of src 2
        _paint_ball(mask1, (36.0, 59.0, 25.0), 4.5, 3)  # SPLIT daughter 2 of src 2
        _paint_ball(mask1, (52.0, 28.0, 54.0), 6.2, 4)  # MERGE target of src 3 & 4
        _paint_ball(mask1, (15.0, 58.0, 58.0), 4.8, 5)  # APP de novo lesion far from src 5

        st0 = uot.StudyVolumeData(
            study_idx=0,
            tp=0,
            group_name="BASELINE",
            family="PET_CT",
            modality="PET",
            structural_ds_name="Fixed_CT_Volume_0.nii.gz",
            functional_ds_name=None,
            lesion_ds_name="PET_Lesions_0.nii.gz",
            lesion_node_name="PET_Lesions_0",
            anatomy_ds_name=None,
            shape_zyx=shape,
            spacing_zyx_mm=sp_zyx,
            origin_zyx_mm=(0.0, 0.0, 0.0),
            structural_vol=vol0,
            lesion_mask=mask0,
            instances=uot.extract_lesion_instances(mask0, sp_zyx, study_idx=0, tp=0, modality="PET", lesion_node_name="PET_Lesions_0"),
        )
        st1 = uot.StudyVolumeData(
            study_idx=1,
            tp=1,
            group_name="TFM_1",
            family="PET_CT",
            modality="PET",
            structural_ds_name="Fixed_CT_Volume_1.nii.gz",
            functional_ds_name=None,
            lesion_ds_name="PET_Lesions_1.nii.gz",
            lesion_node_name="PET_Lesions_1",
            anatomy_ds_name=None,
            shape_zyx=shape,
            spacing_zyx_mm=sp_zyx,
            origin_zyx_mm=(0.0, 0.0, 0.0),
            structural_vol=vol1,
            lesion_mask=mask1,
            instances=uot.extract_lesion_instances(mask1, sp_zyx, study_idx=1, tp=1, modality="PET", lesion_node_name="PET_Lesions_1"),
        )

        cfg_svf = uot.UOTTrackingConfig(
            reg_backend="torch_svf",
            cost_mode="hybrid",
            l_0_mm=14.0,
            rho_base=2.2,
            svf_iters_coarse=25,
            svf_iters_fine=15,
        )
        res_svf = uot.track_pair_uot(st0, st1, config=cfg_svf)
        by_src_seg = {inst.segment_int: res_svf.src_events[inst.instance_id] for inst in st0.instances}
        by_dst_seg = {inst.segment_int: res_svf.dst_events[inst.instance_id] for inst in st1.instances}

        self.assertEqual(by_src_seg[1], "CONT")
        self.assertEqual(by_src_seg[2], "SPLIT")
        self.assertEqual(by_src_seg[3], "MERGE")
        self.assertEqual(by_src_seg[4], "MERGE")
        self.assertEqual(by_src_seg[5], "DIS")
        self.assertEqual(by_dst_seg[5], "APP")

        # Verify sitk backend & 4b cost mode also execute cleanly with positive Jacobians
        cfg_sitk = uot.UOTTrackingConfig(reg_backend="sitk", cost_mode="4b", l_0_mm=15.0, rho_base=2.2)
        res_sitk = uot.track_pair_uot(st0, st1, config=cfg_sitk)
        self.assertEqual(res_sitk.reg_backend_used, "sitk_demons")
        self.assertGreater(res_sitk.mean_jacobian, 0.5)

        # Verify external NIfTI displacement field loader
        with tempfile.TemporaryDirectory() as tmpd:
            ext_path = os.path.join(tmpd, "disp.nii.gz")
            # NIfTI shape (X, Y, Z, 3) with +10 mm in uz (channel 2)
            disp_xyz = np.zeros((shape[2], shape[1], shape[0], 3), dtype=np.float32)
            disp_xyz[..., 2] = 10.0
            aff = np.diag([sp_zyx[2], sp_zyx[1], sp_zyx[0], 1.0])
            nib.save(nib.Nifti1Image(disp_xyz, aff), ext_path)
            cfg_ext = uot.UOTTrackingConfig(reg_backend="external", disp_field_path=ext_path, cost_mode="4a", l_0_mm=14.0)
            res_ext = uot.track_pair_uot(st0, st1, config=cfg_ext)
            self.assertEqual(res_ext.reg_backend_used, "external")
            by_src_ext = {inst.segment_int: res_ext.src_events[inst.instance_id] for inst in st0.instances}
            self.assertEqual(by_src_ext[1], "CONT")
            self.assertEqual(by_src_ext[2], "SPLIT")
            self.assertEqual(by_src_ext[3], "MERGE")
            self.assertEqual(by_src_ext[5], "DIS")

        # Verify FUGW solver recovers global shifted constellation correspondence without registration
        const0 = [st0.instances[0], st0.instances[4]]  # two well-separated lesions of different positions
        # Shift constellation by +200 mm (breaking Euclidean alignment)
        const1 = [
            uot.LesionInstance(
                instance_id="f0",
                study_idx=1,
                tp=1,
                modality="MRI",
                lesion_node_name="M1",
                segment_int=1,
                cc_idx=1,
                display_name="f0",
                voxel_count=const0[0].voxel_count,
                volume_mm3=const0[0].volume_mm3,
                radius_mm=const0[0].radius_mm,
                mass=const0[0].mass,
                centroid_zyx_mm=tuple(c + 200.0 for c in const0[0].centroid_zyx_mm),
                centroid_vox_zyx=const0[0].centroid_vox_zyx,
                bbox_zyx=const0[0].bbox_zyx,
                organ_category="prostate",
            ),
            uot.LesionInstance(
                instance_id="f1",
                study_idx=1,
                tp=1,
                modality="MRI",
                lesion_node_name="M1",
                segment_int=2,
                cc_idx=1,
                display_name="f1",
                voxel_count=const0[1].voxel_count,
                volume_mm3=const0[1].volume_mm3,
                radius_mm=const0[1].radius_mm,
                mass=const0[1].mass,
                centroid_zyx_mm=tuple(c + 200.0 for c in const0[1].centroid_zyx_mm),
                centroid_vox_zyx=const0[1].centroid_vox_zyx,
                bbox_zyx=const0[1].bbox_zyx,
                organ_category="bone",
            ),
        ]
        const0[0].organ_category = "prostate"
        const0[1].organ_category = "bone"
        g_fugw, _ = uot.solve_fugw_plan(const0, const1, lam=2.5, mu=2.5, eps=0.1)
        self.assertGreater(g_fugw[0, 0], g_fugw[0, 1] * 5.0)
        self.assertGreater(g_fugw[1, 1], g_fugw[1, 0] * 5.0)

    def test_synthetic_hdf5_roundtrip_and_matches_schema(self):
        """Verify multi-TP + empty-TP + MRI companion + SPECT HDF5 roundtrip & backup invariants."""
        with tempfile.TemporaryDirectory() as tmpd:
            h5_path = os.path.join(tmpd, "synthetic_case.h5")
            shape = (20, 24, 24)
            sp_xyz = np.array([1.5, 1.5, 3.0], dtype=np.float64)
            orig_xyz = np.array([-10.0, -20.0, -30.0], dtype=np.float64)

            with h5py.File(h5_path, "w") as f:
                # BASELINE (TP0 PET/CT)
                b_grp = f.create_group("BASELINE")
                ct0 = np.random.RandomState(42).normal(0.0, 20.0, size=shape).astype(np.float32)
                suv0 = np.ones(shape, dtype=np.float32)
                les0 = np.zeros(shape, dtype=np.int16)
                les0[4:8, 6:10, 6:10] = 1  # prostate tumor
                les0[12:15, 14:17, 14:17] = 2  # urinary bladder physiological uptake (should be filtered!)
                suv0[les0 == 1] = 18.0
                anat0 = np.zeros(shape, dtype=np.uint16)
                anat0[3:9, 5:11, 5:11] = 31  # prostate
                anat0[11:16, 13:18, 13:18] = 45  # urinary_bladder
                anat0[1:4, 1:8, 1:8] = 10  # lung_lower_lobe_left

                for dn, arr in [
                    ("Fixed_CT_Volume_0.nii.gz", ct0),
                    ("SUV_PET_Image_0.nii.gz", suv0),
                    ("PET_Lesions_0.nii.gz", les0),
                    ("max_anatomy.nii.gz", anat0),
                ]:
                    ds = b_grp.create_dataset(dn, data=arr)
                    ds.attrs["spacing"] = sp_xyz
                    ds.attrs["origin"] = orig_xyz

                # TFM_1: Follow-up PET/CT TP1 (lesion 1 persists)
                g1 = f.create_group("TFM_Transform_FollowUp_to_Baseline_1.tfm")
                les1 = np.zeros(shape, dtype=np.int16)
                les1[4:8, 6:10, 6:10] = 1
                ds_ct1 = g1.create_dataset("Fixed_CT_Volume_1.nii.gz", data=ct0.copy())
                ds_ct1.attrs["spacing"] = sp_xyz
                ds_ct1.attrs["origin"] = orig_xyz
                # Intentionally omit spacing attr on PET_Lesions_1 to test fallback!
                g1.create_dataset("PET_Lesions_1.nii.gz", data=les1)

                # TFM_2: Follow-up PET/CT TP2 (empty mask -> DIS)
                g2 = f.create_group("TFM_Transform_FollowUp_to_Baseline_2.tfm")
                ds_ct2 = g2.create_dataset("Fixed_CT_Volume_2.nii.gz", data=ct0.copy())
                ds_ct2.attrs["spacing"] = sp_xyz
                ds_ct2.attrs["origin"] = orig_xyz
                g2.create_dataset("PET_Lesions_2.nii.gz", data=np.zeros(shape, dtype=np.int16))

                # TFM_3 (T2 MRI) and TFM_4 (ADC MRI sharing PET_Lesions_3.nii.gz!)
                les_mri = np.zeros(shape, dtype=np.int16)
                les_mri[3:9, 5:11, 5:11] = 1  # MRI prostate ROI containing PET lesion 1
                mri_anat = np.zeros(shape, dtype=np.uint16)
                mri_anat[3:9, 5:11, 5:11] = 1  # Peripheral Zone (NOT nvseg_bladder!)

                for idx_m, mod_m in [(3, "T2"), (4, "ADC")]:
                    gm = f.create_group(f"TFM_Transform_FollowUp_to_Baseline_{idx_m}.tfm")
                    t2_vol = np.zeros(shape, dtype=np.float32)
                    t2_vol[2:12, 3:18, 3:18] = 300.0
                    ds_m = gm.create_dataset(f"Fixed_CT_Volume_{idx_m}.nii.gz", data=t2_vol)
                    ds_m.attrs["spacing"] = sp_xyz
                    ds_m.attrs["origin"] = orig_xyz
                    gm.create_dataset("PET_Lesions_3.nii.gz", data=les_mri)
                    gm.create_dataset("max_anatomy.nii.gz", data=mri_anat)

                meta = f.create_group("_meta_")
                sh = [
                    {"name": "Fixed_CT_Volume_0", "type": "vtkMRMLScalarVolumeNode", "modality": "CT"},
                    {"name": "PET_Lesions_0", "type": "vtkMRMLSegmentationNode", "segments": ["Prostate_Primary", "Bladder_Hotspot"]},
                    {
                        "name": "Transform_FollowUp_to_Baseline_1",
                        "type": "vtkMRMLLinearTransformNode",
                        "children": [
                            {"name": "Fixed_CT_Volume_1", "type": "vtkMRMLScalarVolumeNode", "modality": "CT"},
                            {"name": "PET_Lesions_1", "type": "vtkMRMLSegmentationNode", "segments": ["Prostate_FU1"]},
                        ],
                    },
                    {
                        "name": "Transform_FollowUp_to_Baseline_2",
                        "type": "vtkMRMLLinearTransformNode",
                        "children": [
                            {"name": "Fixed_CT_Volume_2", "type": "vtkMRMLScalarVolumeNode", "modality": "CT"},
                            {"name": "PET_Lesions_2", "type": "vtkMRMLSegmentationNode", "segments": []},
                        ],
                    },
                    {
                        "name": "Transform_FollowUp_to_Baseline_3",
                        "type": "vtkMRMLLinearTransformNode",
                        "modality": "T2",
                        "children": [
                            {"name": "Fixed_CT_Volume_3", "type": "vtkMRMLScalarVolumeNode", "modality": "T2"},
                            {"name": "PET_Lesions_3", "type": "vtkMRMLSegmentationNode", "segments": ["MRI_Prostate_ROI"]},
                        ],
                    },
                    {
                        "name": "Transform_FollowUp_to_Baseline_4",
                        "type": "vtkMRMLLinearTransformNode",
                        "modality": "ADC",
                        "children": [
                            {"name": "Fixed_CT_Volume_4", "type": "vtkMRMLScalarVolumeNode", "modality": "ADC"},
                            {"name": "PET_Lesions_3", "type": "vtkMRMLSegmentationNode", "segments": ["MRI_Prostate_ROI"]},
                        ],
                    },
                ]
                dt_utf8 = h5py.string_dtype(encoding="utf-8")
                meta.create_dataset("scene_hierarchy.json", data=json.dumps(sh), dtype=dt_utf8)
                meta.create_dataset(
                    "max_anatomy_labels.json",
                    data=json.dumps({"1": "nvseg_bladder", "10": "lung_lower_lobe_left", "31": "prostate", "45": "urinary_bladder"}),
                    dtype=dt_utf8,
                )
                meta.create_dataset(
                    "prostate_anatomy_labels.json",
                    data=json.dumps({"1": "Peripheral Zone (PZ)", "2": "Transition Zone (TZ)"}),
                    dtype=dt_utf8,
                )
                prior_matches = [{"name": "PET_Lesions_0", "raw_lesion": "Segment_1", "node": "parent", "group_id": 1, "children": []}]
                meta.create_dataset("matches.json", data=json.dumps(prior_matches), dtype=dt_utf8)

            # 1. Dry-run must NOT alter the HDF5 file
            cfg = uot.UOTTrackingConfig(reg_backend="none", cost_mode="hybrid")
            rep_dry = uot.track_hdf5_case(h5_path, config=cfg, dry_run=True, write_matches=True)
            with h5py.File(h5_path, "r") as f:
                self.assertNotIn("uot_lesion_tracking.json", f["_meta_"])
                self.assertNotIn("matches_pre_uot_backup.json", f["_meta_"])

            # Verify MRI lesion was NOT falsely excluded as nvseg_bladder (label 1)
            mri_t2_study = [s for s in rep_dry["studies"] if s["study_idx"] == 3][0]
            self.assertEqual(mri_t2_study["instance_count"], 1)
            self.assertEqual(mri_t2_study["instances"][0]["primary_organ"], "Peripheral Zone (PZ)")
            # Verify baseline bladder hotspot (lid 2) WAS excluded
            base_study = [s for s in rep_dry["studies"] if s["study_idx"] == 0][0]
            self.assertEqual(base_study["excluded_physiological_lids"], [2])
            self.assertEqual(base_study["spacing_zyx_mm"], [3.0, 1.5, 1.5])

            # 2. Write run with write_matches=True must persist tracking JSON, backup, and matches.json
            out_json = os.path.join(tmpd, "report.json")
            uot.track_hdf5_case(h5_path, config=cfg, dry_run=False, write_matches=True, output_json_path=out_json)
            self.assertTrue(os.path.isfile(out_json))

            with h5py.File(h5_path, "r") as f:
                meta = f["_meta_"]
                self.assertIn("uot_lesion_tracking.json", meta)
                self.assertIn("matches_pre_uot_backup.json", meta)
                matches = json.loads(meta["matches.json"][()].decode() if isinstance(meta["matches.json"][()], bytes) else str(meta["matches.json"][()]))
                self.assertEqual(len(matches), 1)
                grp0 = matches[0]
                self.assertEqual(grp0["name"], "PET_Lesions_0")
                self.assertEqual(grp0["raw_lesion"], "Segment_1")
                self.assertEqual(grp0["node"], "parent")
                child_nodes = {(c["name"], c["raw_lesion"]) for c in grp0["children"]}
                self.assertEqual(child_nodes, {("PET_Lesions_1", "Segment_1"), ("PET_Lesions_3", "Segment_1")})
                for c in grp0["children"]:
                    self.assertIn(c["match_type"], {"UOT_CONT", "UOT_SPLIT", "UOT_MERGE"})


if __name__ == "__main__":
    unittest.main()
