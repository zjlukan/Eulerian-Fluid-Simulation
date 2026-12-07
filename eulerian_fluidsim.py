import numpy as np
import math
import taichi as ti
from matplotlib import pyplot as plt
from matplotlib import colors
from matplotlib.animation import FuncAnimation

count = 0


class fluid:
    x_cells: int
    y_cells: int
    num_cells: int
    height: int
    u_grid: np.array
    v_grid: np.array
    p_grid: np.array
    s_grid: np.array
    m_grid: np.array
    density: int = 1000.0

    def __init__(self, x, y, h):
        self.x_cells = x + 2
        self.y_cells = y + 2  # extra border cells
        self.num_cells = self.x_cells * self.y_cells
        self.height = h  # grid spacing, in meters
        self.u_grid = np.zeros((self.y_cells, self.x_cells))  # horizontal flow grid
        self.v_grid = np.zeros((self.y_cells, self.x_cells))  # vertical flow grid
        self.p_grid = np.zeros((self.y_cells, self.x_cells))  # pressure grid
        self.s_grid = np.ones((self.y_cells, self.x_cells))  # obstacle grid
        self.m_grid = np.ones((self.y_cells, self.x_cells))  # mass grid for smoke simulation

    def integrate(self, dt, g):
        for j in range(1, self.y_cells - 1):  # last row of cells don't account for gravity
            for i in range(1, self.x_cells):
                if self.s_grid[j, i] != 0 and self.s_grid[j - 1, i] != 0:
                    self.v_grid[j, i] += g * dt  # if cell is not an obstacle and not above one, update vertical flow

    def solve(self, n, dt, scene):
        cp = (self.density * self.height) / dt
        for _ in range(n):
            for j in range(1, self.y_cells - 1):
                for i in range(1, self.x_cells - 1):
                    if self.s_grid[j, i] == 0:  # obstacle
                        continue

                    sx0 = self.s_grid[j, i - 1]
                    sx1 = self.s_grid[j, i + 1]
                    sy0 = self.s_grid[j - 1, i]
                    sy1 = self.s_grid[j + 1, i]
                    s = sx0 + sx1 + sy0 + sy1  # number of obstacles surrounding the cell

                    if s == 0:
                        continue

                    div = self.u_grid[j, i + 1] - self.u_grid[j, i] + self.v_grid[j + 1, i] - self.v_grid[j, i]
                    p = -div / s
                    p *= 1.9  # speed up convergence
                    self.p_grid[j, i] += p * cp  # update pressure

                    self.u_grid[j, i] -= sx0 * p
                    self.u_grid[j, i + 1] += sx1 * p
                    self.v_grid[j, i] -= sy0 * p
                    self.v_grid[j + 1, i] += sy1 * p

    def extrapolate(self):
        self.u_grid[0] = self.u_grid[1].copy()
        self.u_grid[self.y_cells-1] = self.u_grid[self.y_cells-2].copy()  # border cells are a copy of their neighbors

        for j in range(self.y_cells):
            self.v_grid[j, 0] = self.v_grid[j, 1]
            self.v_grid[j, self.x_cells-1] = self.v_grid[j, self.x_cells-2]

    def avg_velo(self, i, j):
        return (self.v_grid[j, i-1] + self.v_grid[j, i] + self.v_grid[j+1, i-1] + self.v_grid[j+1, i]) * 0.25

    def avg_u(self, i, j):
        return (self.u_grid[j-1, i] + self.u_grid[j, i] + self.u_grid[j-1, i+1] + self.u_grid[j, i+1]) * 0.25

    def sample_field(self, x, y, field):
        h1 = 1.0/self.height
        h2 = 0.5 * self.height
        x = max(min(x, self.x_cells*self.height), self.height)
        y = max(min(y, self.y_cells * self.height), self.height)
        dx = 0.0
        dy = 0.0

        f = None

        match field:
            case 'u':
                f = self.u_grid
                dy = h2
            case 'v':
                f = self.v_grid
                dx = h2
            case 's':
                f = self.m_grid
                dx = h2
                dy = h2

        x0 = min(math.floor((x-dx)*h1), self.x_cells-1)
        tx = ((x-dx) - x0*self.height) * h1
        x1 = min(x0+1, self.x_cells-1)

        y0 = min(math.floor((y - dy) * h1), self.y_cells - 1)
        ty = ((y - dy) - y0 * self.height) * h1
        y1 = min(y0 + 1, self.y_cells - 1)

        sx = 1.0 - tx
        sy = 1.0 - ty

        return sx*sy * f[y0, x0] + tx*sy * f[y0, x1] + tx*ty * f[y1, x1] + sx*ty * f[y1, x0]

    def advect_velo(self, dt):
        global count
        new_u = self.u_grid.copy()
        new_v = self.v_grid.copy()

        for j in range(1, self.y_cells):
            for i in range(1, self.x_cells):
                count += 1

                if self.s_grid[j, i] != 0 and self.s_grid[j, i-1] != 0 and j < self.y_cells-1:
                    x = i*self.height
                    y = (j + 0.5) * self.height
                    u = self.u_grid[j, i]
                    v = self.avg_velo(i, j)
                    x = x - dt*u  # backtrack to find where the "particle" came from
                    y = y - dt*v
                    u = self.sample_field(x, y, 'u')
                    new_u[j, i] = u

                if self.s_grid[j, i] != 0 and self.s_grid[j-1, i] != 0 and i < self.x_cells - 1:
                    x = (i + 0.5) * self.height
                    y = j*self.height
                    u = self.avg_u(i, j)
                    v = self.v_grid[j, i]
                    x = x - dt*u
                    y = y - dt*v
                    v = self.sample_field(x, y, 'v')
                    new_v[j, i] = v

        self.u_grid = new_u.copy()
        self.v_grid = new_v.copy()

    def advect_smoke(self, dt):
        new_m = self.m_grid.copy()

        h2 = 0.5 * self.height

        for j in range(1, self.y_cells-1):
            for i in range(1, self.x_cells-1):
                if self.s_grid[j, i] != 0.0:
                    u = (self.u_grid[j, i] + self.u_grid[j, i+1]) * 0.5
                    v = (self.v_grid[j, i] + self.v_grid[j+1, i]) * 0.5
                    x = i*self.height + h2 - dt*u
                    y = j*self.height + h2 - dt*v

                    new_m[j, i] = self.sample_field(x, y, 's')

        self.m_grid = new_m.copy()

    def simulate(self, dt, g, n, scene):
        self.integrate(dt, g)
        self.p_grid = np.zeros((self.y_cells, self.x_cells))
        self.solve(n, dt, scene)
        self.extrapolate()
        self.advect_velo(dt)
        self.advect_smoke(dt)


l = [
    [
    [0, 2, 5, 0, 0],
    [0, 2, 5, 0, 0],
    [0, 2, 5, 0, 0],
    [0, 2, 5, 0, 0],
    [0, 2, 5, 0, 0]
],
    [
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0]
    ],
    [
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0]
    ],
    [
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0]
    ],
    [
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0],
        [0, 2, 5, 0, 0]
    ],
]
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(l, cmap='gray', vmin=0, vmax=1, origin='lower')
'''
f = fluid(500, 500, 0.5)

# walls: bottom, top, left solid; right column stays open
f.s_grid[0, :] = 0
f.s_grid[-1, :] = 0
f.s_grid[:, 0] = 0

# obstacle
f.s_grid[45:55, 45:55] = 0.0

f.s_grid[48:50, 18:20] = 0.0

# inflow + smoke source in the same rows
f.u_grid[40:60, 1] = 10.0
f.m_grid[40:60, 0] = 0.0

fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(f.m_grid, cmap='gray', vmin=0, vmax=1, origin='lower', animated=True)


def update(frame):
    print(frame)
    if frame == 10:
        f.u_grid[40:60, 1] = 0.0
        f.m_grid[40:60, 0] = 1.0
    f.simulate(0.1, 0.0, 40, None)
    im.set_array(f.m_grid)
    return [im]


ani = FuncAnimation(
    fig,
    update,
    frames=200,      # Number of frames (or an iterable of values)
    interval=30,     # Delay between frames in milliseconds
    repeat=False,
    blit=True        # Only redraw parts of the plot that changed (faster)
)

plt.show()
'''
# ani.save("animation.mp4", writer="ffmpeg", fps=30)