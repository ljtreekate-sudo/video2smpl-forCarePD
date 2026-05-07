import os
import sys
import cv2
import numpy as np
import torch
import time
import tyro
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__) + '/..')
from data_config import SMPLX_PATH
from convert_prompthmr_to_carepd import convert_results_to_carepd
from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
from prompt_hmr.vis.viser import viser_vis_human, viser_vis_world4d
from prompt_hmr.vis.traj import get_floor_mesh
from pipeline import Pipeline


def main(input_video='data/examples/boxing_short.mp4', 
         output_root='results',
         static_camera=False,
         run_viser=True,
         viser_total=1500, 
         viser_subsample=1,
         run_convert=False,
         carepd_output_pkl='',
         carepd_export_6d_npz='',
         carepd_fps=30,
         carepd_subject_prefix='prompthmr',
         carepd_walk_prefix='video',
         carepd_smooth_window=1,
         carepd_updrs_gait=None,
         carepd_medication='',
         carepd_other='converted_from_prompthmr'):

    def _run_convert(results_pkl_path: str, output_folder_path: str):
        out_pkl = carepd_output_pkl.strip() if isinstance(carepd_output_pkl, str) else ''
        out_npz = carepd_export_6d_npz.strip() if isinstance(carepd_export_6d_npz, str) else ''
        medication = carepd_medication.strip() if isinstance(carepd_medication, str) else ''
        if not out_pkl:
            out_pkl = str(Path(output_folder_path) / 'carepd.pkl')
        convert_results_to_carepd(
            input_results_pkl=results_pkl_path,
            output_carepd_pkl=out_pkl,
            fps=carepd_fps,
            subject_prefix=carepd_subject_prefix,
            walk_prefix=carepd_walk_prefix,
            smooth_window=carepd_smooth_window,
            export_6d_npz=out_npz or None,
            updrs_gait=carepd_updrs_gait,
            medication=medication or None,
            other=carepd_other,
        )

    smplx = SMPLX_Layer(SMPLX_PATH).cuda()

    output_folder = os.path.join(output_root, Path(input_video).stem)
    results_pkl = os.path.join(output_folder, "results.pkl")

    if os.path.exists(results_pkl):
        print(f'Reconstruction exists, skip: {results_pkl}')
        if run_convert:
            _run_convert(results_pkl, output_folder)
        return 

    pipeline = Pipeline(static_cam=static_camera)
    results = pipeline.__call__(input_video, 
                                output_folder, 
                                save_only_essential=True)

    if run_convert:
        _run_convert(results_pkl, output_folder)

    # Viser
    if run_viser:
        # Downsample for viser visualization
        images = pipeline.images[:viser_total][::viser_subsample]
        world4d = pipeline.create_world4d(step=viser_subsample, total=viser_total)
        world4d = {i:world4d[k] for i,k in enumerate(world4d)}

        # Get vertices
        all_verts = []
        for k in world4d:
            world3d = world4d[k]
            if len(world3d['track_id']) == 0: # no people
                continue
            rotmat = axis_angle_to_matrix(world3d['pose'].reshape(-1, 55, 3))
            verts = smplx(global_orient = rotmat[:,:1].cuda(),
                        body_pose = rotmat[:,1:22].cuda(),
                        betas = world3d['shape'].cuda(),
                        transl = world3d['trans'].cuda()).vertices.cpu().numpy()
            
            world3d['vertices'] = verts
            all_verts.append(torch.tensor(verts, dtype=torch.bfloat16))

        all_verts = torch.cat(all_verts)
        [gv, gf, gc] = get_floor_mesh(all_verts, scale=2)

    
        server, gui = viser_vis_world4d(images, 
                                        world4d, 
                                        smplx.faces, 
                                        floor=[gv, gf],
                                        init_fps=30/viser_subsample)
        
        url = f'https://localhost:{server.get_port()}'
        print(f'Please use this url to view the results: {url}')
        print('For longer video, it will take a few seconds for the webpage to load.')

        gui_playing, gui_timestep, gui_framerate, num_frames = gui
        while True:
            # Update the timestep if we're playing.
            if gui_playing.value:
                gui_timestep.value = (gui_timestep.value + 1) % num_frames

            time.sleep(1.0 / gui_framerate.value)
        


if __name__ == '__main__':
    tyro.cli(main)