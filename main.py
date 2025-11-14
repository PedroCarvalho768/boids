"""High-density Boids simulation optimized for large flocks."""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

import pygame


def _hex_to_rgb(code: str) -> Tuple[int, int, int]:
	code = code.lstrip("#")
	return tuple(int(code[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _clamp_color(value: float) -> int:
	return max(0, min(255, int(value)))


# ---------- Simulation Constants ----------

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
FPS_TARGET = 60
BOID_COUNT = 500
MIN_BIRD_SIZE = 9.0
MAX_BIRD_SIZE = 18.0
MIN_START_SPEED = 140.0  # pixels / second
MAX_START_SPEED = 240.0
MAX_SPEED = 320.0
MAX_FORCE = 210.0
COHESION_RADIUS = 52.0
ALIGN_RADIUS = 40.0
SEPARATION_RADIUS = 28.0
COHESION_WEIGHT = 0.6
ALIGN_WEIGHT = 1.8
SEPARATION_WEIGHT = 4.2
NOISE_FORCE = 28.0
TOROIDAL_CELL_SIZE = 52  # >= max interaction radius for grid search
BOID_BODY_RADIUS_FACTOR = 0.5

# Obstacle configuration
OBSTACLE_COUNT = 14
OBSTACLE_MIN_RADIUS = 24.0
OBSTACLE_MAX_RADIUS = 58.0
OBSTACLE_AVOID_MARGIN = 38.0
OBSTACLE_AVOID_WEIGHT = 5.0
OBSTACLE_BOUNCE_DAMPING = 0.55
OBSTACLE_LOOKAHEAD_TIME = 0.55
OBSTACLE_LOOKAHEAD_WEIGHT = 12.0
OBSTACLE_SIDE_FORCE = 180.0
MOUSE_CHASE_FORCE = 740.0
MOUSE_CHASE_RADIUS = 360.0
MOUSE_SIDE_FORCE = 320.0
ACCELERATION_BOOST = 1.6

BACKGROUND_COLOR = (16, 13, 10)
BOID_COLORS = tuple(
	_hex_to_rgb(code)
	for code in ("#ff79c6", "#bd93f9", "#8be9fd", "#f1fa8c", "#ffb86c")
)
UI_COLOR = (139, 233, 253)
OBSTACLE_FILL = (238, 207, 212)
OBSTACLE_OUTLINE = (238, 207, 212)
SWIRL_FORCE = 70.0


HALF_WIDTH = SCREEN_WIDTH / 2
HALF_HEIGHT = SCREEN_HEIGHT / 2
COHESION_RADIUS_SQ = COHESION_RADIUS * COHESION_RADIUS
ALIGN_RADIUS_SQ = ALIGN_RADIUS * ALIGN_RADIUS
SEPARATION_RADIUS_SQ = SEPARATION_RADIUS * SEPARATION_RADIUS
MIN_SPEED_SQ = MIN_START_SPEED * MIN_START_SPEED
MAX_SPEED_SQ = MAX_SPEED * MAX_SPEED
NEIGHBOR_OFFSETS = (
	(-1, -1), (-1, 0), (-1, 1),
	(0, -1), (0, 0), (0, 1),
	(1, -1), (1, 0), (1, 1),
)


def _limit_xy(x: float, y: float, max_length: float) -> Tuple[float, float]:
	length_sq = x * x + y * y
	if length_sq == 0.0 or length_sq <= max_length * max_length:
		return x, y
	scale = max_length / math.sqrt(length_sq)
	return x * scale, y * scale


def _scale_to(x: float, y: float, new_length: float) -> Tuple[float, float]:
	length_sq = x * x + y * y
	if length_sq == 0.0:
		return new_length, 0.0
	scale = new_length / math.sqrt(length_sq)
	return x * scale, y * scale


def _wrap_delta(origin: float, target: float, span: float, half_span: float) -> float:
	delta = target - origin
	if delta > half_span:
		delta -= span
	elif delta < -half_span:
		delta += span
	return delta


class Boid:
	"""Single agent storing scalar kinematics for minimal overhead."""

	__slots__ = (
		"x",
		"y",
		"vx",
		"vy",
		"ax",
		"ay",
		"size",
		"mass",
		"base_color",
		"style_phase",
		"style_speed",
		"swirl_sign",
		"swirl_strength",
		"max_force",
		"max_speed",
	)

	def __init__(self) -> None:
		self.size = random.uniform(MIN_BIRD_SIZE, MAX_BIRD_SIZE)
		self.mass = self.size / MIN_BIRD_SIZE
		self.base_color = random.choice(BOID_COLORS)
		self.style_phase = random.uniform(0.0, math.tau)
		self.style_speed = random.uniform(0.7, 1.5)
		self.swirl_sign = random.choice((-1.0, 1.0))
		self.swirl_strength = random.uniform(0.25, 1.0)
		self.max_speed = max(MAX_SPEED * (1.0 - 0.18 * (self.mass - 1.0)), MAX_SPEED * 0.6)
		self.max_force = MAX_FORCE / self.mass
		self.x = 0.0
		self.y = 0.0
		self.vx = 0.0
		self.vy = 0.0
		self.ax = 0.0
		self.ay = 0.0
		self.reset()

	def reset(self) -> None:
		self.x = random.uniform(0, SCREEN_WIDTH)
		self.y = random.uniform(0, SCREEN_HEIGHT)
		angle = random.uniform(0.0, math.tau)
		speed = random.uniform(MIN_START_SPEED, MAX_START_SPEED)
		self.vx = math.cos(angle) * speed
		self.vy = math.sin(angle) * speed
		self.ax = 0.0
		self.ay = 0.0

	def apply_force_xy(self, fx: float, fy: float) -> None:
		fx, fy = _limit_xy(fx, fy, self.max_force * ACCELERATION_BOOST)
		self.ax += fx / self.mass
		self.ay += fy / self.mass

	def integrate(self, dt: float) -> None:
		self.ax, self.ay = _limit_xy(self.ax, self.ay, self.max_force)
		self.vx += self.ax * dt
		self.vy += self.ay * dt
		self.vx, self.vy = _limit_xy(self.vx, self.vy, self.max_speed)
		if self.vx * self.vx + self.vy * self.vy < MIN_SPEED_SQ:
			self.vx, self.vy = _scale_to(self.vx, self.vy, MIN_START_SPEED)
		self.x = (self.x + self.vx * dt) % SCREEN_WIDTH
		self.y = (self.y + self.vy * dt) % SCREEN_HEIGHT
		self.ax = 0.0
		self.ay = 0.0

	def draw(self, surface: pygame.Surface) -> None:
		vx, vy = self.vx, self.vy
		speed_sq = vx * vx + vy * vy
		if speed_sq <= 1e-5:
			dx, dy = 1.0, 0.0
			speed = 0.0
		else:
			inv_len = 1.0 / math.sqrt(speed_sq)
			dx = vx * inv_len
			dy = vy * inv_len
			speed = math.sqrt(speed_sq)
		perp_x = -dy
		perp_y = dx
		speed_factor = min(1.0, speed / self.max_speed)
		pulse = 0.5 + 0.5 * math.sin(self.style_phase * 1.6)
		glow = 0.6 + 0.3 * speed_factor + 0.3 * pulse
		color = (
			_clamp_color(self.base_color[0] * glow),
			_clamp_color(self.base_color[1] * glow),
			_clamp_color(self.base_color[2] * glow),
		)
		tip = (self.x + dx * self.size, self.y + dy * self.size)
		left = (
			self.x - dx * self.size * 0.35 + perp_x * self.size * 0.6,
			self.y - dy * self.size * 0.35 + perp_y * self.size * 0.6,
		)
		right = (
			self.x - dx * self.size * 0.35 - perp_x * self.size * 0.6,
			self.y - dy * self.size * 0.35 - perp_y * self.size * 0.6,
		)
		pygame.draw.polygon(surface, color, (tip, left, right))


class Obstacle:
	"""Simple circular obstacle that boids avoid."""

	__slots__ = ("x", "y", "radius")

	def __init__(self, x: float, y: float, radius: float) -> None:
		self.x = x
		self.y = y
		self.radius = radius

	def draw(self, surface: pygame.Surface) -> None:
		pygame.draw.circle(surface, OBSTACLE_FILL, (int(self.x), int(self.y)), int(self.radius))
		pygame.draw.circle(surface, OBSTACLE_OUTLINE, (int(self.x), int(self.y)), int(self.radius), 2)


def generate_obstacles(count: int) -> List[Obstacle]:
	obstacles: List[Obstacle] = []
	for _ in range(count):
		radius = random.uniform(OBSTACLE_MIN_RADIUS, OBSTACLE_MAX_RADIUS)
		x = random.uniform(radius, SCREEN_WIDTH - radius)
		y = random.uniform(radius, SCREEN_HEIGHT - radius)
		obstacles.append(Obstacle(x, y, radius))
	return obstacles


class Flock:
	"""Container that updates all boids using spatial hashing."""

	def __init__(self, size: int):
		self.boids: List[Boid] = [Boid() for _ in range(size)]
		self.grid_width = max(1, math.ceil(SCREEN_WIDTH / TOROIDAL_CELL_SIZE))
		self.grid_height = max(1, math.ceil(SCREEN_HEIGHT / TOROIDAL_CELL_SIZE))
		self.grid: List[List[List[int]]] = [
			[[] for _ in range(self.grid_height)] for _ in range(self.grid_width)
		]
		self.cell_lookup: List[Tuple[int, int]] = [(0, 0)] * size
		self._rebuild_grid()

	def reset(self) -> None:
		for boid in self.boids:
			boid.reset()
		self._rebuild_grid()

	def update(
		self,
		dt: float,
		obstacles: Sequence[Obstacle],
		mouse_target: Tuple[float, float] | None,
		mouse_active: bool,
	) -> None:
		self._rebuild_grid()
		grid = self.grid
		boids = self.boids
		gw = self.grid_width
		gh = self.grid_height
		for idx, boid in enumerate(boids):
			boid.style_phase = (boid.style_phase + boid.style_speed * dt) % (math.tau * 2.0)
			swirl_wave = math.sin(boid.style_phase) * boid.swirl_strength
			if abs(swirl_wave) > 1e-3 and (boid.vx or boid.vy):
				swirl_x = -boid.vy
				swirl_y = boid.vx
				if swirl_x or swirl_y:
					swirl_x, swirl_y = _scale_to(swirl_x, swirl_y, boid.max_speed)
					mag = SWIRL_FORCE * swirl_wave * boid.swirl_sign
					boid.apply_force_xy(swirl_x * mag, swirl_y * mag)
			speed_sq = boid.vx * boid.vx + boid.vy * boid.vy
			speed = math.sqrt(speed_sq)
			cell_x, cell_y = self.cell_lookup[idx]
			align_x = align_y = 0.0
			coh_x = coh_y = 0.0
			sep_x = sep_y = 0.0
			align_count = coh_count = sep_count = 0
			for dx_off, dy_off in NEIGHBOR_OFFSETS:
				nx = (cell_x + dx_off) % gw
				ny = (cell_y + dy_off) % gh
				for neighbor_idx in grid[nx][ny]:
					if neighbor_idx == idx:
						continue
					neighbor = boids[neighbor_idx]
					dx = _wrap_delta(boid.x, neighbor.x, SCREEN_WIDTH, HALF_WIDTH)
					dy = _wrap_delta(boid.y, neighbor.y, SCREEN_HEIGHT, HALF_HEIGHT)
					dist_sq = dx * dx + dy * dy
					if dist_sq == 0.0:
						continue
					if dist_sq < SEPARATION_RADIUS_SQ:
						inv_dist = 1.0 / math.sqrt(dist_sq)
						sep_x -= dx * inv_dist
						sep_y -= dy * inv_dist
						sep_count += 1
					if dist_sq < ALIGN_RADIUS_SQ:
						align_x += neighbor.vx
						align_y += neighbor.vy
						align_count += 1
					if dist_sq < COHESION_RADIUS_SQ:
						coh_x += dx
						coh_y += dy
						coh_count += 1
			if align_count:
				align_x /= align_count
				align_y /= align_count
				align_x, align_y = _scale_to(align_x, align_y, boid.max_speed)
				steer_x = align_x - boid.vx
				steer_y = align_y - boid.vy
				boid.apply_force_xy(steer_x * ALIGN_WEIGHT, steer_y * ALIGN_WEIGHT)
			if coh_count:
				coh_x /= coh_count
				coh_y /= coh_count
				coh_x, coh_y = _scale_to(coh_x, coh_y, boid.max_speed)
				steer_x = coh_x - boid.vx
				steer_y = coh_y - boid.vy
				boid.apply_force_xy(steer_x * COHESION_WEIGHT, steer_y * COHESION_WEIGHT)
			if sep_count:
				sep_x /= sep_count
				sep_y /= sep_count
				sep_x, sep_y = _scale_to(sep_x, sep_y, boid.max_speed)
				steer_x = sep_x - boid.vx
				steer_y = sep_y - boid.vy
				boid.apply_force_xy(steer_x * SEPARATION_WEIGHT, steer_y * SEPARATION_WEIGHT)
			closest_obs = None
			closest_dx = closest_dy = 0.0
			closest_dist_sq = float("inf")
			if speed > 1e-3:
				dir_x = boid.vx / speed
				dir_y = boid.vy / speed
				lookahead = (speed * OBSTACLE_LOOKAHEAD_TIME) + boid.size * 0.5
				future_x = boid.x + dir_x * lookahead
				future_y = boid.y + dir_y * lookahead
				for obstacle in obstacles:
					rad = obstacle.radius + OBSTACLE_AVOID_MARGIN
					dx_future = _wrap_delta(future_x, obstacle.x, SCREEN_WIDTH, HALF_WIDTH)
					dy_future = _wrap_delta(future_y, obstacle.y, SCREEN_HEIGHT, HALF_HEIGHT)
					dist_sq = dx_future * dx_future + dy_future * dy_future
					if dist_sq < rad * rad and dist_sq < closest_dist_sq:
						closest_dist_sq = dist_sq
						closest_obs = obstacle
						closest_dx = dx_future
						closest_dy = dy_future
			if closest_obs is not None:
				avoid_x, avoid_y = _scale_to(-closest_dx, -closest_dy, boid.max_speed)
				steer_x = avoid_x - boid.vx
				steer_y = avoid_y - boid.vy
				boid.apply_force_xy(steer_x * OBSTACLE_LOOKAHEAD_WEIGHT, steer_y * OBSTACLE_LOOKAHEAD_WEIGHT)
				if speed > 1e-3:
					perp_x = -boid.vy / speed
					perp_y = boid.vx / speed
					bias = 1.0 - min(math.sqrt(closest_dist_sq) / (closest_obs.radius + OBSTACLE_AVOID_MARGIN), 1.0)
					boid.apply_force_xy(perp_x * OBSTACLE_SIDE_FORCE * bias * boid.swirl_sign, perp_y * OBSTACLE_SIDE_FORCE * bias * boid.swirl_sign)
			for obstacle in obstacles:
				dx = _wrap_delta(boid.x, obstacle.x, SCREEN_WIDTH, HALF_WIDTH)
				dy = _wrap_delta(boid.y, obstacle.y, SCREEN_HEIGHT, HALF_HEIGHT)
				effective_radius = obstacle.radius + OBSTACLE_AVOID_MARGIN
				dist_sq = dx * dx + dy * dy
				if dist_sq < effective_radius * effective_radius:
					dist = math.sqrt(dist_sq) if dist_sq > 1e-9 else 0.0
					influence = (1.0 - min(dist / effective_radius, 1.0)) ** 2
					desired_x, desired_y = _scale_to(-dx, -dy, boid.max_speed)
					steer_x = desired_x - boid.vx
					steer_y = desired_y - boid.vy
					boid.apply_force_xy(steer_x * OBSTACLE_AVOID_WEIGHT * influence, steer_y * OBSTACLE_AVOID_WEIGHT * influence)
			if mouse_active and mouse_target is not None:
				dx = _wrap_delta(boid.x, mouse_target[0], SCREEN_WIDTH, HALF_WIDTH)
				dy = _wrap_delta(boid.y, mouse_target[1], SCREEN_HEIGHT, HALF_HEIGHT)
				dist_sq = dx * dx + dy * dy
				if 1e-6 < dist_sq < MOUSE_CHASE_RADIUS * MOUSE_CHASE_RADIUS:
					dist = math.sqrt(dist_sq)
					desired_x, desired_y = _scale_to(dx, dy, boid.max_speed)
					steer_x = desired_x - boid.vx
					steer_y = desired_y - boid.vy
					bias = 1.0 - min(dist / MOUSE_CHASE_RADIUS, 1.0)
					boid.apply_force_xy(steer_x * MOUSE_CHASE_FORCE * bias, steer_y * MOUSE_CHASE_FORCE * bias)
					if speed > 1e-3:
						perp_x = -boid.vy / speed
						perp_y = boid.vx / speed
						boid.apply_force_xy(perp_x * MOUSE_SIDE_FORCE * boid.swirl_sign * bias, perp_y * MOUSE_SIDE_FORCE * boid.swirl_sign * bias)
			nx = random.uniform(-1.0, 1.0)
			ny = random.uniform(-1.0, 1.0)
			noise_len_sq = nx * nx + ny * ny
			if noise_len_sq > 1e-9:
				scale = NOISE_FORCE / math.sqrt(noise_len_sq)
				boid.apply_force_xy(nx * scale, ny * scale)
		for boid in boids:
			boid.integrate(dt)
		self._rebuild_grid()
		self._resolve_obstacle_collisions(obstacles)
		self._rebuild_grid()
		self._resolve_boid_collisions()

	def draw(self, surface: pygame.Surface) -> None:
		for boid in self.boids:
			boid.draw(surface)

	def _rebuild_grid(self) -> None:
		for column in self.grid:
			for cell in column:
				cell.clear()
		for idx, boid in enumerate(self.boids):
			cell = self._cell_for_point((boid.x, boid.y))
			self.grid[cell[0]][cell[1]].append(idx)
			self.cell_lookup[idx] = cell

	def _cell_for_point(self, point: Tuple[float, float]) -> Tuple[int, int]:
		x = int(point[0] // TOROIDAL_CELL_SIZE) % self.grid_width
		y = int(point[1] // TOROIDAL_CELL_SIZE) % self.grid_height
		return x, y

	def _resolve_obstacle_collisions(self, obstacles: Sequence[Obstacle]) -> None:
		for boid in self.boids:
			for obstacle in obstacles:
				dx = _wrap_delta(obstacle.x, boid.x, SCREEN_WIDTH, HALF_WIDTH)
				dy = _wrap_delta(obstacle.y, boid.y, SCREEN_HEIGHT, HALF_HEIGHT)
				dist_sq = dx * dx + dy * dy
				min_clearance = obstacle.radius + boid.size * 0.35
				if dist_sq < min_clearance * min_clearance:
					dist = math.sqrt(dist_sq) if dist_sq > 1e-9 else 0.0
					if dist == 0.0:
						nx, ny = 1.0, 0.0
					else:
						nx = dx / dist
						ny = dy / dist
					boid.x = (obstacle.x + nx * (min_clearance + 1.0)) % SCREEN_WIDTH
					boid.y = (obstacle.y + ny * (min_clearance + 1.0)) % SCREEN_HEIGHT
					vn = boid.vx * nx + boid.vy * ny
					if vn < 0.0:
						impulse = (1.0 + OBSTACLE_BOUNCE_DAMPING) * vn
						boid.vx -= impulse * nx
						boid.vy -= impulse * ny
						boid.vx, boid.vy = _limit_xy(boid.vx, boid.vy, boid.max_speed)

	def _resolve_boid_collisions(self) -> None:
		boids = self.boids
		gw = self.grid_width
		gh = self.grid_height
		for idx, boid in enumerate(boids):
			cell_x, cell_y = self.cell_lookup[idx]
			for dx_off, dy_off in NEIGHBOR_OFFSETS:
				nx = (cell_x + dx_off) % gw
				ny = (cell_y + dy_off) % gh
				for neighbor_idx in self.grid[nx][ny]:
					if neighbor_idx <= idx:
						continue
					neighbor = boids[neighbor_idx]
					dx = _wrap_delta(boid.x, neighbor.x, SCREEN_WIDTH, HALF_WIDTH)
					dy = _wrap_delta(boid.y, neighbor.y, SCREEN_HEIGHT, HALF_HEIGHT)
					min_dist = (boid.size + neighbor.size) * BOID_BODY_RADIUS_FACTOR
					dist_sq = dx * dx + dy * dy
					if dist_sq >= min_dist * min_dist:
						continue
					if dist_sq <= 1e-9:
						angle = random.uniform(0.0, math.tau)
						norm_x = math.cos(angle)
						norm_y = math.sin(angle)
						dist = 0.0
					else:
						dist = math.sqrt(dist_sq)
						norm_x = dx / dist
						norm_y = dy / dist
					overlap = min_dist - dist
					total_mass = boid.mass + neighbor.mass
					move_boid = overlap * (neighbor.mass / total_mass)
					move_neighbor = overlap * (boid.mass / total_mass)
					boid.x = (boid.x - norm_x * move_boid) % SCREEN_WIDTH
					boid.y = (boid.y - norm_y * move_boid) % SCREEN_HEIGHT
					neighbor.x = (neighbor.x + norm_x * move_neighbor) % SCREEN_WIDTH
					neighbor.y = (neighbor.y + norm_y * move_neighbor) % SCREEN_HEIGHT
					rel_vx = boid.vx - neighbor.vx
					rel_vy = boid.vy - neighbor.vy
					vn = rel_vx * norm_x + rel_vy * norm_y
					if vn > 0.0:
						damp = vn * 0.5
						boid.vx -= damp * norm_x
						boid.vy -= damp * norm_y
						neighbor.vx += damp * norm_x
						neighbor.vy += damp * norm_y
						boid.vx, boid.vy = _limit_xy(boid.vx, boid.vy, boid.max_speed)
						neighbor.vx, neighbor.vy = _limit_xy(neighbor.vx, neighbor.vy, neighbor.max_speed)


def _draw_hud(surface: pygame.Surface, font: pygame.font.Font, fps: float, boid_count: int, obstacle_count: int) -> None:
	text = (
		f"FPS: {fps:05.1f} | Boids: {boid_count} | Obstacles: {obstacle_count} | "
		"Space=Shuffle Obstacles | R=Reset Flock | Hold LMB=Lure"
	)
	render = font.render(text, True, UI_COLOR)
	surface.blit(render, (14, 12))


def main() -> None:
	pygame.init()
	pygame.display.set_caption("Dracula Boids")
	screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.HWSURFACE | pygame.DOUBLEBUF)
	clock = pygame.time.Clock()
	font = pygame.font.SysFont("Consolas", 18)
	flock = Flock(BOID_COUNT)
	obstacles = generate_obstacles(OBSTACLE_COUNT)
	running = True
	mouse_target: Tuple[float, float] | None = None
	mouse_active = False
	while running:
		elapsed = clock.tick(FPS_TARGET)
		dt = max(elapsed / 1000.0, 1e-4)
		for event in pygame.event.get():
			if event.type == pygame.QUIT:
				running = False
			elif event.type == pygame.KEYDOWN:
				if event.key == pygame.K_SPACE:
					obstacles = generate_obstacles(OBSTACLE_COUNT)
				elif event.key == pygame.K_r:
					flock.reset()
		mouse_buttons = pygame.mouse.get_pressed(3)
		mouse_active = bool(mouse_buttons[0])
		mouse_target = pygame.mouse.get_pos() if mouse_active else None
		flock.update(dt, obstacles, mouse_target, mouse_active)
		screen.fill(BACKGROUND_COLOR)
		for obstacle in obstacles:
			obstacle.draw(screen)
		flock.draw(screen)
		# _draw_hud(screen, font, clock.get_fps(), len(flock.boids), len(obstacles))
		pygame.display.flip()
	pygame.quit()


if __name__ == "__main__":
	main()
