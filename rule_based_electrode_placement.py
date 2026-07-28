"""
rule_based_electrode_placement.py

Standalone script: load a mesh's saved UVC fields (ab, rvlv/rvlv_ep, aprt,
boundary_markers), derive the cardiac frame, and place Mason-Likar limb
electrodes (LA, RA, LL, RL) using population Euler angles from Smith et al.
2025 (eLife, UK Biobank healthy female cohort).

Run as: python rule_based_electrode_placement.py

CAVEATS:
  - Smith 2025's own electrode ground truth is itself an estimate (standard
    positions placed on personalised torso reconstructions), not measured
    truth -- best available population anchor, not gospel.
  - Population Euler angles are means +/- SD for a general healthy female
    cohort; a single mean-angle placement is a point estimate, not
    personalised to this specific patient's torso.
  - Anthropometric mm constants below are rough general-population
    estimates, not verified against a specific anthropometric survey --
    replace with real figures if/when available.
  - Postpartum-but-non-pregnant assumed close enough to general healthy
    female population (per earlier discussion) -- flag as an assumption
    if this reaches a methods section.
"""
import meshio
import numpy as np
from boundary_tagging import get_ds_frame


# ============================================================ CONFIG ===
case_id = "POP-HT_01-08"
diastasis_csv = "diastasis_results_popht.csv"
ds_frame = get_ds_frame(diastasis_csv, case_id)
print(f"{case_id}: DS frame {ds_frame}")
DIR = f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
MESH_WITH_FIELDS_PATH = DIR + f"{case_id}/{case_id}_DS_frame{ds_frame:03d}_with_fields.xdmf"  # anything meshio/pyvista can read (.xdmf, .vtu, .vtk, .msh)
OUTPUT_ELECTRODES_PATH = DIR + f"{case_id}_electrodes_xyz.npy"

AB_FIELD_NAME = "ab"
RVLV_FIELD_NAME = "rvlv"
APRT_FIELD_NAME = "aprt"
BOUNDARY_MARKER_FIELD_NAME = "boundary_markers"
LV_ENDO_MARKER = 1
RV_ENDO_MARKER = 2

# Population Euler angles, healthy female cohort, Smith et al. 2025 (eLife)
SPIN_ALPHA_DEG = 44.0
VERTICALITY_BETA_DEG = -59.5
TILT_GAMMA_DEG = -23.6

# Generic adult female anthropometric torso proportions (mm) -- rough
# estimates, not verified against a specific survey.
CHEST_HALF_WIDTH_MM = 180.0
CHEST_HALF_DEPTH_MM = 100.0
TORSO_LENGTH_CLAVICLE_TO_ILIAC_MM = 420.0
CLAVICLE_ABOVE_HEART_BASE_MM = 60.0
LL_FRACTION_DOWN_TORSO = 0.65

# Vertical drop below clavicle level to reach the relevant intercostal space (mm)
V1V2_DROP_BELOW_CLAVICLE_MM = 90.0   # ~4th intercostal space
V4V5V6_DROP_BELOW_CLAVICLE_MM = 120.0  # ~5th intercostal space

# Lateral offsets from sternal midline (mm)
STERNAL_HALF_WIDTH_MM = 20.0          # V1/V2: just either side of sternum
MIDCLAVICULAR_OFFSET_MM = 90.0        # V4: midclavicular line
ANTERIOR_AXILLARY_OFFSET_MM = 140.0   # V5: anterior axillary line
MIDAXILLARY_OFFSET_MM = 175.0         # V6: midaxillary line

# --- additional CONFIG for elliptical torso cross-section ---
TORSO_ELLIPSE_HALF_WIDTH_MM = CHEST_HALF_WIDTH_MM   # reuse existing constant
TORSO_ELLIPSE_HALF_DEPTH_MM = CHEST_HALF_DEPTH_MM   # reuse existing constant

# Angular position of each precordial electrode around the torso ellipse,
# measured from anterior midline (0 deg = straight ahead, positive = toward
# RA/RL side per the anatomical convention already fixed above)
V1_ANGLE_DEG = -8.0    # just right of sternal midline
V2_ANGLE_DEG = 8.0     # just left of sternal midline (V1/V2 close together, near-flat)
V4_ANGLE_DEG = 45.0    # midclavicular line, curving around
V5_ANGLE_DEG = 65.0    # anterior axillary line
V6_ANGLE_DEG = 80.0    # midaxillary line, close to the torso side
# =========================================================================


def load_mesh_and_axes(path):
    """Load mesh + fields, and derive apex/base landmarks and cardiac
    frame directly from ab/rvlv/aprt point_data -- no dependency on any
    separately-saved axes file."""
    mesh = meshio.read(path)
    points = mesh.points

    for name in (AB_FIELD_NAME, RVLV_FIELD_NAME, APRT_FIELD_NAME, BOUNDARY_MARKER_FIELD_NAME):
        if name not in mesh.point_data:
            raise KeyError(f"'{name}' not found in point_data: {list(mesh.point_data.keys())}")

    ab = mesh.point_data[AB_FIELD_NAME]
    rvlv = mesh.point_data[RVLV_FIELD_NAME]
    aprt = mesh.point_data[APRT_FIELD_NAME]
    markers = mesh.point_data[BOUNDARY_MARKER_FIELD_NAME]

    # apex = node with ab close to 0 (using the boundary, not interior, to
    # avoid picking a stray low-ab interior node)
    boundary_idx = np.where(markers != 0)[0]
    apex_idx_local = np.argmin(ab[boundary_idx])
    apex_xyz = points[boundary_idx][apex_idx_local]

    # base centroid = mean position of the most basal boundary nodes (ab close to 1)
    base_thresh = np.percentile(ab[boundary_idx], 95)
    base_idx = boundary_idx[ab[boundary_idx] >= base_thresh]
    basal_centroid = points[base_idx].mean(axis=0)

    ab_axis = basal_centroid - apex_xyz
    ab_axis /= np.linalg.norm(ab_axis)

    # LV->RV direction: gradient direction of rvlv, approximated via
    # difference of RV-marker and LV-marker centroids (simple, robust)
    lv_pts = points[markers == LV_ENDO_MARKER]
    rv_pts = points[markers == RV_ENDO_MARKER]
    septal_normal = rv_pts.mean(axis=0) - lv_pts.mean(axis=0)
    septal_normal -= np.dot(septal_normal, ab_axis) * ab_axis  # orthogonalise vs ab_axis
    septal_normal /= np.linalg.norm(septal_normal)

    # anterior-posterior direction: gradient direction of aprt, approximated
    # via difference of high-aprt and low-aprt boundary node centroids
    aprt_boundary = aprt[boundary_idx]
    ant_idx = boundary_idx[aprt_boundary >= np.percentile(aprt_boundary, 90)]
    post_idx = boundary_idx[aprt_boundary <= np.percentile(aprt_boundary, 10)]
    pa_direction = points[ant_idx].mean(axis=0) - points[post_idx].mean(axis=0)
    pa_direction -= np.dot(pa_direction, ab_axis) * ab_axis
    pa_direction -= np.dot(pa_direction, septal_normal) * septal_normal
    pa_direction /= np.linalg.norm(pa_direction)

    return ab_axis, septal_normal, pa_direction, apex_xyz, basal_centroid


def rotation_matrix_from_euler(alpha_deg, beta_deg, gamma_deg):
    a, b, g = np.deg2rad([alpha_deg, beta_deg, gamma_deg])
    Rz_alpha = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx_beta = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz_gamma = np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1]])
    return Rz_alpha @ Rx_beta @ Rz_gamma


def torso_frame_from_cardiac_axes(ab_axis, septal_normal, pa_direction,
                                   alpha_deg=SPIN_ALPHA_DEG,
                                   beta_deg=VERTICALITY_BETA_DEG,
                                   gamma_deg=TILT_GAMMA_DEG):
    cardiac_z = ab_axis
    cardiac_x = -septal_normal
    cardiac_y = -pa_direction
    cardiac_frame = np.column_stack([cardiac_x, cardiac_y, cardiac_z])
    R = rotation_matrix_from_euler(alpha_deg, beta_deg, gamma_deg)
    torso_frame = cardiac_frame @ R.T

    lr_axis, ap_axis, si_axis = torso_frame[:, 0], torso_frame[:, 1], torso_frame[:, 2]
    return (si_axis / np.linalg.norm(si_axis),
            ap_axis / np.linalg.norm(ap_axis),
            lr_axis / np.linalg.norm(lr_axis))


def place_mason_likar_limb_electrodes(base_centroid, si_axis, ap_axis, lr_axis):
    clavicle_center = base_centroid + si_axis * CLAVICLE_ABOVE_HEART_BASE_MM

    RA = clavicle_center - lr_axis * CHEST_HALF_WIDTH_MM
    LA = clavicle_center + lr_axis * CHEST_HALF_WIDTH_MM

    down_torso_offset = -si_axis * (TORSO_LENGTH_CLAVICLE_TO_ILIAC_MM * LL_FRACTION_DOWN_TORSO)
    lateral_offset = lr_axis * CHEST_HALF_WIDTH_MM
    anterior_offset = ap_axis * CHEST_HALF_DEPTH_MM * 0.5

    LL = clavicle_center + down_torso_offset + lateral_offset + anterior_offset
    RL = clavicle_center + down_torso_offset - lateral_offset + anterior_offset

    return {"LA": LA, "RA": RA, "LL": LL, "RL": RL}


def place_precordial_electrodes(basal_centroid, si_axis, ap_axis, lr_axis):
    """Precordial electrodes placed around an elliptical torso cross-section
    (ap_axis/lr_axis plane), at clinically standard angular positions from
    the anterior midline, rather than on a single flat plane."""
    clavicle_center = basal_centroid + si_axis * CLAVICLE_ABOVE_HEART_BASE_MM

    def point_on_ellipse(level_center, angle_deg):
        angle_rad = np.deg2rad(angle_deg)
        return (level_center
                - ap_axis * (TORSO_ELLIPSE_HALF_DEPTH_MM * np.cos(angle_rad))
                + lr_axis * (TORSO_ELLIPSE_HALF_WIDTH_MM * np.sin(angle_rad)))

    v12_level = clavicle_center - si_axis * V1V2_DROP_BELOW_CLAVICLE_MM
    v456_level = clavicle_center - si_axis * V4V5V6_DROP_BELOW_CLAVICLE_MM

    V1 = point_on_ellipse(v12_level, V1_ANGLE_DEG)
    V2 = point_on_ellipse(v12_level, V2_ANGLE_DEG)
    V4 = point_on_ellipse(v456_level, V4_ANGLE_DEG)
    V5 = point_on_ellipse(v456_level, V5_ANGLE_DEG)
    V6 = point_on_ellipse(v456_level, V6_ANGLE_DEG)
    V3 = (V2 + V4) / 2.0   # midpoint stays as-is, standard clinical convention

    return {"V1": V1, "V2": V2, "V3": V3, "V4": V4, "V5": V5, "V6": V6}


def electrodes_dict_to_ten_electrode_list(limb_electrodes, precordial_electrodes):
    """[LA, RA, LL, RL, V1..V6] order expected by ecg.ten_electrodes_to_twelve_leads."""
    LA, RA, LL, RL = (limb_electrodes["LA"], limb_electrodes["RA"],
                      limb_electrodes["LL"], limb_electrodes["RL"])
    V = [precordial_electrodes[f"V{i}"] for i in range(1, 7)]
    return [LA, RA, LL, RL] + V


def visualise_placement(mesh_path, ab_axis, septal_normal, pa_direction,
                         apex_xyz, basal_centroid, si_axis, ap_axis, lr_axis,
                         limb_electrodes, precordial_electrodes):
    import pyvista as pv

    mesh = pv.read(mesh_path) if not mesh_path.endswith(".xdmf") else pv.from_meshio(meshio.read(mesh_path))

    p = pv.Plotter()
    p.add_mesh(mesh, color="lightcoral", opacity=0.35, show_edges=False, label="myocardium")

    arrow_scale = np.linalg.norm(basal_centroid - apex_xyz) * 1.2
    p.add_arrows(np.array([basal_centroid]), np.array([ab_axis]), mag=arrow_scale,
                 color="red", label="cardiac Z (ab_axis)")
    p.add_arrows(np.array([basal_centroid]), np.array([-septal_normal]), mag=arrow_scale * 0.6,
                 color="blue", label="cardiac X (-septal_normal)")
    p.add_arrows(np.array([basal_centroid]), np.array([-pa_direction]), mag=arrow_scale * 0.6,
                 color="green", label="cardiac Y (pa_direction)")

    p.add_arrows(np.array([basal_centroid]), np.array([si_axis]), mag=arrow_scale,
                 color="black", label="torso SI axis")
    p.add_arrows(np.array([basal_centroid]), np.array([ap_axis]), mag=arrow_scale * 0.6,
                 color="gray", label="torso AP axis")
    p.add_arrows(np.array([basal_centroid]), np.array([lr_axis]), mag=arrow_scale * 0.6,
                 color="purple", label="torso LR axis")

    p.add_mesh(pv.PolyData(np.array([basal_centroid])), color="red", point_size=15,
               render_points_as_spheres=True, label="apex")
    p.add_mesh(pv.PolyData(np.array([basal_centroid])), color="orange", point_size=15,
               render_points_as_spheres=True, label="base centroid")

    limb_colors = {"LA": "yellow", "RA": "cyan", "LL": "magenta", "RL": "brown"}
    for name, pos in limb_electrodes.items():
        p.add_mesh(pv.PolyData(np.array([pos])), color=limb_colors[name],
                    point_size=20, render_points_as_spheres=True, label=name)

    precordial_colors = {"V1": "darkred", "V2": "darkorange", "V3": "gold",
                          "V4": "darkgreen", "V5": "darkblue", "V6": "indigo"}
    for name, pos in precordial_electrodes.items():
        p.add_mesh(pv.PolyData(np.array([pos])), color=precordial_colors[name],
                    point_size=16, render_points_as_spheres=True, label=name)

    p.add_legend(size=(0.2, 0.2), loc='upper right')
    p.add_text("Rule-based electrode placement check (all 10 electrodes)", font_size=12)
    p.show()

if __name__ == "__main__":
    ab_axis, septal_normal, pa_direction, apex_xyz, basal_centroid = \
        load_mesh_and_axes(MESH_WITH_FIELDS_PATH)

    si_axis, ap_axis, lr_axis = torso_frame_from_cardiac_axes(ab_axis, septal_normal, pa_direction)

    limb_electrodes = place_mason_likar_limb_electrodes(basal_centroid, si_axis, ap_axis, lr_axis)
    precordial_electrodes = place_precordial_electrodes(basal_centroid, si_axis, ap_axis, lr_axis)

    print(f"Limb electrodes (mm): {limb_electrodes}")
    print(f"Precordial electrodes (mm): {precordial_electrodes}")

    electrodes_xyz_mm = electrodes_dict_to_ten_electrode_list(limb_electrodes, precordial_electrodes)
    electrodes_xyz_um = [tuple(np.array(e) * 1000.0) for e in electrodes_xyz_mm]

    np.save(OUTPUT_ELECTRODES_PATH, electrodes_xyz_um)
    print(f"Saved electrode positions to {OUTPUT_ELECTRODES_PATH}")

    visualise_placement(MESH_WITH_FIELDS_PATH, ab_axis, septal_normal, pa_direction,
                        apex_xyz, basal_centroid, si_axis, ap_axis, lr_axis,
                        limb_electrodes, precordial_electrodes)