"""Interactive 3D view of shock_wall output (.vtu files), with pyvista.

Opens the .vtu files of a run (convert_type = 'vtuBCCmpi', saveprim = T) in
one window, with a slider to step through them in time:

    python view_shock_3d.py output/shock_wall*.vtu
    python view_shock_3d.py output/shock_wall*.vtu --var b2 --mode slices
    python view_shock_3d.py output/shock_wall*.vtu --mode contour --iso 1.7 \
        --color-by x
    python view_shock_3d.py output/shock_wall*.vtu --edges --scale 1 8 8

Modes: 'box' (the outside of the domain, coloured), 'slices' (three
orthogonal slices through --center), 'contour' (iso-surfaces of the
variable, e.g. the shock front as an iso-surface of rho between rho1 and
rho2, coloured by --color-by: another variable, or x to show how the front
ripples) and 'volume' (volume rendering, resampled to a uniform grid).

Keys in the window: v cycles the variable, e toggles the cell edges (the
AMR mesh), and the slider picks the snapshot. Variables: those in the file
(rho v1 v2 v3 p b1 b2 b3 psi) and the derived T (= p/rho), B (|B|),
v (|v|), beta and level (the AMR level).

Without a window: --screenshot frame.png renders the last file (or the one
--index picks), --movie run.mp4 renders all of them (needs imageio-ffmpeg).

Needs pyvista (uv sync --extra viz3d).
"""

import argparse
import math
import sys

import numpy as np
import pyvista as pv

DERIVED = ['T', 'B', 'v', 'beta', 'level']


class Snapshots:
    """The .vtu files of a run, read on first use, with derived variables"""

    def __init__(self, files, scale):
        self.files = sorted(files)
        self.scale = scale
        self._cache = {}
        self._dv1 = None

    def __len__(self):
        return len(self.files)

    def time(self, i):
        mesh = self.mesh(i)
        return float(mesh.field_data['TIME'][0]) if 'TIME' in mesh.field_data else math.nan

    def mesh(self, i):
        if i not in self._cache:
            # AGILE writes every block with its own corner points; merge the
            # coincident ones, or interpolating to the points (contours,
            # slices) would break at every block boundary, e.g. leave a hole
            # in the shock surface wherever the shock sits on one
            mesh = pv.read(self.files[i]).clean()
            self._add_derived(mesh)
            if any(s != 1.0 for s in self.scale):
                mesh = mesh.scale(self.scale, inplace=False)
            self._cache[i] = mesh
        return self._cache[i]

    def _add_derived(self, mesh):
        cd = mesh.cell_data
        if all(k in cd for k in ('rho', 'p')):
            cd['T'] = cd['p'] / cd['rho']
        if all(k in cd for k in ('b1', 'b2', 'b3')):
            b2 = cd['b1']**2 + cd['b2']**2 + cd['b3']**2
            cd['B'] = np.sqrt(b2)
            if 'p' in cd:
                cd['beta'] = 2 * cd['p'] / np.maximum(b2, 1e-300)
        if all(k in cd for k in ('v1', 'v2', 'v3')):
            cd['v'] = np.sqrt(cd['v1']**2 + cd['v2']**2 + cd['v3']**2)
        # AMR level from the cell volume: each level halves every edge.
        # Relative to the largest cell of the first file read, so a file
        # with no level-1 cell left would be off by a constant.
        vol = mesh.compute_cell_sizes(length=False, area=False)['Volume']
        if self._dv1 is None:
            self._dv1 = vol.max()
        cd['level'] = 1 + np.round(np.log2(self._dv1 / vol) / 3).astype(int)

    def variables(self):
        cd = self.mesh(0).cell_data
        return [k for k in cd.keys() if k != 'psi'] + (['psi'] if 'psi' in cd else [])


class Viewer:
    def __init__(self, snaps, args, off_screen=False):
        self.snaps = snaps
        self.args = args
        self.var = args.var
        self.edges = args.edges
        self.index = len(snaps) - 1 if args.index is None else args.index
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=(1400, 800))
        self.plotter.set_background('white')
        self.clim = None

    @property
    def shown(self):
        """the variable the colours show: --color-by on a contour"""
        if self.args.mode == 'contour' and self.args.color_by:
            return self.args.color_by
        return self.var

    def _clim_of(self, name):
        """one colour range for all snapshots, so they can be compared"""
        lo, hi = math.inf, -math.inf
        for i in range(len(self.snaps)):
            mesh = self.snaps.mesh(i)
            vals = (mesh.cell_centers().points[:, 0] / self.snaps.scale[0]
                    if name == 'x' else mesh.cell_data[name])
            lo, hi = min(lo, float(vals.min())), max(hi, float(vals.max()))
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        return [lo, hi]

    def _clim(self):
        if self.args.clim:
            return self.args.clim
        return self._clim_of(self.shown)

    def _geometry(self, mesh):
        mode = self.args.mode
        if mode == 'box':
            try:
                return mesh.extract_surface(algorithm='dataset_surface')
            except TypeError:            # pyvista before the algorithm keyword
                return mesh.extract_surface()
        if mode == 'slices':
            c = self.args.center or mesh.center
            return mesh.slice_orthogonal(x=c[0], y=c[1], z=c[2])
        if mode == 'contour':
            pts = mesh.cell_data_to_point_data()
            iso = self.args.iso or list(np.linspace(*self._clim_of(self.var), 5)[1:-1])
            surf = pts.contour(isosurfaces=iso, scalars=self.var)
            surf.point_data['x'] = surf.points[:, 0] / self.snaps.scale[0]
            return surf
        raise ValueError(mode)

    def draw(self, index=None):
        if index is not None:
            self.index = int(round(index))
        mesh = self.snaps.mesh(self.index)
        mesh.set_active_scalars(self.var, preference='cell')
        p = self.plotter
        bar = dict(title=self.shown, color='black', vertical=True,
                   position_x=0.88, position_y=0.15, height=0.7)
        if self.args.mode == 'volume':
            p.remove_actor('data')
            grid = resample(mesh, self.var, self.args.res)
            p.add_volume(grid, scalars=self.var, clim=self.clim, cmap=self.args.cmap,
                         name='data', scalar_bar_args=bar, opacity='sigmoid')
        else:
            geo = self._geometry(mesh)
            npts = (sum(blk.n_points for blk in geo if blk is not None)
                    if isinstance(geo, pv.MultiBlock) else geo.n_points)
            if npts == 0:                  # e.g. an iso-value nowhere reached
                p.remove_actor('data')
            else:
                p.add_mesh(geo, scalars=self.shown, clim=self.clim,
                           cmap=self.args.cmap, show_edges=self.edges,
                           edge_color='#9c9c9c', name='data',
                           scalar_bar_args=bar, log_scale=self.args.log)
        p.add_mesh(mesh.outline(), color='#666666', name='outline')
        what = (f'{self.var} = {self.args.iso}, coloured by {self.shown}'
                if self.args.mode == 'contour' else self.var)
        p.add_text(f'{what}   t = {self.snaps.time(self.index):.4g}   '
                   f'[{self.index + 1}/{len(self.snaps)}]  '
                   f'{self.snaps.files[self.index]}', position='upper_left',
                   font_size=10, color='black', name='title')

    def cycle_var(self):
        names = self.snaps.variables()
        self.var = names[(names.index(self.var) + 1) % len(names)]
        self.clim = self._clim()
        self.draw()

    def toggle_edges(self):
        self.edges = not self.edges
        self.draw()

    def setup(self):
        self.clim = self._clim()
        self.draw()
        p = self.plotter
        p.show_axes()
        if self.args.view == 'side':
            # from -y and a little above, so that x (the inflow, the shock
            # normal) runs from left to right
            p.view_vector((0.35, -1.0, 0.55), viewup=(0, 0, 1))
        elif self.args.view == 'iso':
            p.view_isometric()
        else:
            getattr(p, f'view_{self.args.view}')()
        p.camera.zoom(self.args.zoom)


def resample(mesh, var, res):
    """The variable on a uniform grid of at most res cells along the longest
    edge, for volume rendering"""
    b = np.array(mesh.bounds).reshape(3, 2)
    size = b[:, 1] - b[:, 0]
    h = size.max() / res
    dims = np.maximum(np.round(size / h).astype(int), 2) + 1
    grid = pv.ImageData(dimensions=dims, spacing=size / (dims - 1), origin=b[:, 0])
    return grid.sample(mesh.cell_data_to_point_data())


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split('\n\n', 1)[1])
    ap.add_argument('files', nargs='+', help='.vtu files')
    ap.add_argument('--var', default='rho', help='variable (default rho)')
    ap.add_argument('--mode', default='box',
                    choices=['box', 'slices', 'contour', 'volume'])
    ap.add_argument('--iso', nargs='+', type=float,
                    help="iso-values for --mode contour (default: 3 between "
                    "the colour limits)")
    ap.add_argument('--color-by', metavar='VAR',
                    help="--mode contour: colour the iso-surface by VAR, or by "
                    "'x' (its position along the normal: shock ripples)")
    ap.add_argument('--center', nargs=3, type=float,
                    help='where the slices cross (default: the domain centre)')
    ap.add_argument('--clim', nargs=2, type=float, help='colour limits')
    ap.add_argument('--cmap', default='viridis')
    ap.add_argument('--log', action='store_true', help='logarithmic colours')
    ap.add_argument('--edges', action='store_true',
                    help='show the cell edges (the AMR mesh)')
    ap.add_argument('--scale', nargs=3, type=float, default=[1.0, 1.0, 1.0],
                    metavar=('SX', 'SY', 'SZ'),
                    help='stretch the axes, e.g. 1 8 8 for a thin domain')
    ap.add_argument('--res', type=int, default=256,
                    help='--mode volume: cells along the longest edge')
    ap.add_argument('--view', default='side',
                    choices=['side', 'iso', 'xy', 'xz', 'yz'],
                    help="camera (default 'side': x from left to right)")
    ap.add_argument('--zoom', type=float, default=1.0)
    ap.add_argument('--index', type=int, help='snapshot to show first')
    ap.add_argument('--screenshot', metavar='PNG',
                    help='render one snapshot to this file, no window')
    ap.add_argument('--movie', metavar='MP4',
                    help='render all snapshots to this movie, no window')
    args = ap.parse_args()

    snaps = Snapshots(args.files, args.scale)
    if args.var not in snaps.variables():
        sys.exit(f'--var {args.var} is not one of {snaps.variables()}')

    batch = args.screenshot or args.movie
    viewer = Viewer(snaps, args, off_screen=bool(batch))
    viewer.setup()

    if args.screenshot:
        viewer.plotter.screenshot(args.screenshot)
        print(f'wrote {args.screenshot}')
    elif args.movie:
        viewer.plotter.open_movie(args.movie, framerate=4)
        for i in range(len(snaps)):
            viewer.draw(i)
            viewer.plotter.write_frame()
        viewer.plotter.close()
        print(f'wrote {args.movie}')
    else:
        p = viewer.plotter
        if len(snaps) > 1:
            p.add_slider_widget(viewer.draw, [0, len(snaps) - 1],
                                value=viewer.index, title='snapshot',
                                pointa=(0.25, 0.08), pointb=(0.75, 0.08),
                                fmt='%.0f', color='black', style='modern')
        p.add_key_event('v', viewer.cycle_var)
        p.add_key_event('e', viewer.toggle_edges)
        p.show()


if __name__ == '__main__':
    main()
