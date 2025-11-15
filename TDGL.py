

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np


@dataclass(slots=True)
class SimulationConfig:
	"""Container for the TDGL simulation parameters."""

	grid_shape: tuple[int, int] = (128, 128)
	sample_length: tuple[float, float] = (20.0, 20.0)
	dt: float = 0.02
	applied_field: float = 0.5
	noise_strength: float = 0.05
	seed: Optional[int] = 1234
	kappa: float = 3.0
	sigma: float = 1.0
	steps: int = 3000
	save_every: int = 100
	psi_output_pattern: Optional[str] = None
	psi_output_compressed: bool = True
	step_noise_strength: float = 0.0


class AbrikosovLatticeSimulation:
	"""Finite-difference TDGL solver with periodic boundary conditions."""

	def __init__(self, config: SimulationConfig) -> None:
		self.config = config
		self.ny, self.nx = config.grid_shape
		self.length_x, self.length_y = config.sample_length
		self.dx = self.length_x / self.nx
		self.dy = self.length_y / self.ny
		stability_dt = 0.1 * min(self.dx, self.dy) ** 2
		if config.dt > stability_dt:
			print(
				"[TDGL] reducing time step from"
				f" {config.dt:.4f} to {stability_dt:.4f} for explicit stability"
			)
		self.dt = min(config.dt, stability_dt)
		self.x = np.linspace(0.0, self.length_x, self.nx, endpoint=False)
		self.y = np.linspace(0.0, self.length_y, self.ny, endpoint=False)
		self.X, self.Y = np.meshgrid(self.x, self.y)
		self.total_flux = self.config.applied_field * self.length_x * self.length_y
		n_flux = round(self.total_flux / (2.0 * np.pi))
		if not np.isclose(self.total_flux, 2.0 * np.pi * n_flux, atol=1e-8, rtol=1e-6):
			print(
				"[TDGL] warning: total flux is not quantised in units of 2π;"
				" magnetic boundary conditions may drift"
			)
		self.phase_x_forward = np.exp(1j * self.config.applied_field * self.length_x * self.y/2)
		self.phase_x_backward = np.conj(self.phase_x_forward)
		self.phase_y_forward = np.exp(-1j * self.config.applied_field * self.length_y * self.x/2)
		self.phase_y_backward = np.conj(self.phase_y_forward)
		self.rng = np.random.default_rng(config.seed)
		self.psi = self._initial_order_parameter()
		self.kappa = config.kappa
		self.sigma = config.sigma
		self.Ax, self.Ay = self._vector_potential()
		self.B = self._calculate_magnetic_field()
		self.Ux, self.Uy = self._link_variables()
		self.step_noise_strength = config.step_noise_strength
		self.history: list[dict[str, np.ndarray]] = []
		self._last_saved_step: Optional[int] = None
		self._save_psi(0)

	def _initial_order_parameter(self) -> np.ndarray:
		base_state = np.ones((self.ny, self.nx), dtype=np.complex128)
		noise = (self.config.noise_strength * (self.rng.normal(size=base_state.shape) + 1j * self.rng.normal(size=base_state.shape)))
		return base_state + noise

	def _vector_potential(self) -> tuple[np.ndarray, np.ndarray]:
		B = self.config.applied_field
		# Ax = -B * self.Y
		# Ay = np.zeros_like(self.X) # Landau gauge
		Ax = -B * self.Y/2
		Ay = B * self.X/2 # symmetric gauge
		return Ax, Ay

	def _link_variables(self) -> tuple[np.ndarray, np.ndarray]:
		Ux = np.exp(-1j * self.Ax * self.dx)
		Uy = np.exp(-1j * self.Ay * self.dy)
		return Ux, Uy

	def covariant_laplacian(self, psi: np.ndarray) -> np.ndarray:
		forward_x = self._roll_psi(psi, -1, axis=1) * self.Ux
		backward_x = self._roll_psi(psi, 1, axis=1) * np.conj(np.roll(self.Ux, 1, axis=1))
		term_x = (forward_x - 2.0 * psi + backward_x) / (self.dx**2)
		forward_y = self._roll_psi(psi, -1, axis=0) * self.Uy
		backward_y = self._roll_psi(psi, 1, axis=0) * np.conj(np.roll(self.Uy, 1, axis=0))
		term_y = (forward_y - 2.0 * psi + backward_y) / (self.dy**2)
		return term_x + term_y

	def update_vector_potential(self, psi: np.ndarray ,Ax: np.ndarray, Ay: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		psi_grad_x = (self._roll_psi(psi, -1, axis=1) - self._roll_psi(psi, 1, axis=1)) / (2 * self.dx)
		psi_grad_y = (self._roll_psi(psi, -1, axis=0) - self._roll_psi(psi, 1, axis=0)) / (2 * self.dy)
		Im_fstar_gradf_x = np.imag(np.conj(psi) * psi_grad_x)
		Im_fstar_gradf_y = np.imag(np.conj(psi) * psi_grad_y)

		curl_a = (self._roll_Ay(Ay, -1, axis=1) - self._roll_Ay(Ay, 1, axis=1)) / (2 * self.dx) - (self._roll_Ax(Ax, -1, axis=0) - self._roll_Ax(Ax, 1, axis=0)) / (2 * self.dy)
		curlcurl_ax = (np.roll(curl_a, -1, axis=0) - np.roll(curl_a, 1, axis=0)) / (2 * self.dy)
		curlcurl_ay = -(np.roll(curl_a, -1, axis=1) - np.roll(curl_a, 1, axis=1)) / (2 * self.dx)

		term_x = Im_fstar_gradf_x - self.kappa**2 * curlcurl_ax - np.abs(psi)**2 * Ax
		term_y = Im_fstar_gradf_y - self.kappa**2 * curlcurl_ay - np.abs(psi)**2 * Ay

		return term_x, term_y

	def _calculate_magnetic_field(self) -> np.ndarray:
		B = (self._roll_Ay(self.Ay, -1, axis=1) - self._roll_Ay(self.Ay, 1, axis=1)) / (2 * self.dx) - (self._roll_Ax(self.Ax, -1, axis=0) - self._roll_Ax(self.Ax, 1, axis=0)) / (2 * self.dy)
		return B

	def _roll_Ax(self, field: np.ndarray, shift: int, axis: int) -> np.ndarray:
		rolled = np.roll(field, shift, axis=axis)
		if axis == 0:
			if shift == -1:
				rolled[:, -1] -= self.config.applied_field * self.length_x  / 2 
			elif shift == 1:
				rolled[:, 0] += self.config.applied_field * self.length_x  / 2
		return rolled
	
	def _roll_Ay(self, field: np.ndarray, shift: int, axis: int) -> np.ndarray:
		rolled = np.roll(field, shift, axis=axis)
		if axis == 1:
			if shift == -1:
				rolled[-1, :] += self.config.applied_field * self.length_y  / 2
			elif shift == 1:
				rolled[0, :] -= self.config.applied_field * self.length_y  / 2
		return rolled
		
	def step_noise(self) -> np.ndarray:
		if self.step_noise_strength <= 0.0:
			return np.zeros_like(self.psi)
		noise = self.step_noise_strength * (self.rng.normal(size=self.psi.shape) + 1j * self.rng.normal(size=self.psi.shape))
		return noise

	def step(self) -> None:
		# Evolve psi
		lap = self.covariant_laplacian(self.psi)
		nonlinear = self.psi * (1.0 - np.abs(self.psi) ** 2)
		self.psi = self.psi + self.dt * (lap + nonlinear + self.step_noise())
		self._enforce_amplitude_limit()

		# Evolve vector potential A (Ax, Ay)
		dAx_dt, dAy_dt = self.update_vector_potential(self.psi ,self.Ax, self.Ay)
		self.Ax = self.Ax + self.dt * dAx_dt /self.sigma
		self.Ay = self.Ay + self.dt * dAy_dt /self.sigma

		self.B = self._calculate_magnetic_field()

		# 更新链变量
		self.Ux, self.Uy = self._link_variables_from_A(self.Ax, self.Ay)

		# self.phase_x_forward = np.exp(-1j * np.sum(self.Ax, axis=1) * self.dx)
		# self.phase_x_backward = np.conj(self.phase_x_forward)
		# self.phase_y_forward = np.exp(-1j * np.sum(self.Ay, axis=0) * self.dy)
		# self.phase_y_backward = np.conj(self.phase_y_forward)

	def _link_variables_from_A(self, Ax, Ay):
		Ux = np.exp(-1j * Ax * self.dx)
		Uy = np.exp(-1j * Ay * self.dy)
		return Ux, Uy

	def _roll_psi(self, field: np.ndarray, shift: int, axis: int) -> np.ndarray:
		rolled = np.roll(field, shift, axis=axis)
		if axis == 1:
			if shift == -1:
				rolled[:, -1] *= self.phase_x_forward
			elif shift == 1:
				rolled[:, 0] *= self.phase_x_backward
		elif axis == 0:
			if shift == -1:
				rolled[-1, :] *= self.phase_y_forward
			elif shift == 1:
				rolled[0, :] *= self.phase_y_backward
		return rolled

	def _enforce_amplitude_limit(self, max_amplitude: float = 5.0) -> None:
		amplitude = np.abs(self.psi)
		mask = amplitude > max_amplitude
		if np.any(mask):
			self.psi[mask] *= max_amplitude / amplitude[mask]

	def run(self, callback: Optional[Callable[[int, "AbrikosovLatticeSimulation"], None]] = None) -> None:
		for step in range(1, self.config.steps + 1):
			self.step()
			if callback is not None:
				callback(step, self)
			if self.config.save_every > 0 and step % self.config.save_every == 0:
				self.history.append(self.snapshot())
				self._save_psi(step)
			if step % 1000 == 0:
				self.step_noise_strength *= 0.95
		self._save_psi(self.config.steps)


	def order_parameter(self) -> np.ndarray:
		return self.psi.copy()

	def order_parameter_magnitude(self) -> np.ndarray:
		return np.abs(self.psi)

	def magnetic_field(self) -> float:
		return self.config.applied_field

	def magnetic_field_map(self) -> np.ndarray:
		return self.B.copy()

	def free_energy_density(self) -> np.ndarray:
		grad_x = (self._roll_psi(self.psi, -1, axis=1) * self.Ux - self.psi) / self.dx
		grad_y = (self._roll_psi(self.psi, -1, axis=0) * self.Uy - self.psi) / self.dy
		kinetic = ( np.abs(grad_x) ** 2 + np.abs(grad_y) ** 2 ) * 2
		potential =  -2* np.abs(self.psi) ** 2 +  np.abs(self.psi) ** 4
		# magnetic = self.B ** 2 * self.kappa ** 2 / 2
		return kinetic + potential 

	def snapshot(self) -> dict[str, np.ndarray]:
		return {
			"psi": self.order_parameter(),
			"|psi|": self.order_parameter_magnitude(),
			"free_energy": self.free_energy_density(),
			"B": self.magnetic_field_map(),
		}

	def save_order_parameter(
		self,
		path: str | Path,
		*,
		step: Optional[int] = None,
		compressed: Optional[bool] = None,
	) -> Path:
		target = Path(path)
		target.parent.mkdir(parents=True, exist_ok=True)
		payload = {
			"psi": self.order_parameter(),
			"x": self.x,
			"y": self.y,
			"B": self.magnetic_field_map(),
			"step": np.array(-1 if step is None else step, dtype=np.int64),
			"applied_field": np.array(self.config.applied_field, dtype=float),
			"dx": np.array(self.dx, dtype=float),
			"dy": np.array(self.dy, dtype=float),
			"free_energy": self.free_energy_density(),
		}
		use_compressed = self.config.psi_output_compressed if compressed is None else compressed
		saver = np.savez_compressed if use_compressed else np.savez
		saver(target, **payload)
		return target

	def _save_psi(self, step: int) -> None:
		pattern = self.config.psi_output_pattern
		if pattern is None or self._last_saved_step == step:
			return
		self.save_order_parameter(pattern.format(step=step), step=step)
		self._last_saved_step = step

	def structure_factor(self, field: Optional[np.ndarray] = None) -> np.ndarray:
		data = np.abs(self.psi) ** 2 if field is None else field
		intensity = np.abs(np.fft.fft2(data)) ** 2
		return np.fft.fftshift(intensity)

	def find_vortex_cores(self, threshold: float = 0.3) -> np.ndarray:
		magnitude = np.abs(self.psi)
		mask = magnitude < threshold
		if not np.any(mask):
			return np.empty((0, 2), dtype=float)
		local_min = mask.copy()
		for rolled in (
			np.roll(magnitude, 1, axis=0),
			np.roll(magnitude, -1, axis=0),
			np.roll(magnitude, 1, axis=1),
			np.roll(magnitude, -1, axis=1),
		):
			local_min &= magnitude <= rolled
		indices = np.column_stack(np.where(local_min))
		if indices.size == 0:
			return np.empty((0, 2), dtype=float)
		positions = np.zeros((indices.shape[0], 2), dtype=float)
		positions[:, 0] = self.x[indices[:, 1]]
		positions[:, 1] = self.y[indices[:, 0]]
		return positions


def evolve_and_collect(config: SimulationConfig) -> tuple[AbrikosovLatticeSimulation, list[dict[str, np.ndarray]]]:
	sim = AbrikosovLatticeSimulation(config)
	sim.run()
	if config.save_every <= 0:
		sim.history.append(sim.snapshot())
	return sim, sim.history


def _default_callback(step: int, solver: AbrikosovLatticeSimulation) -> None:
	if step % 100 == 0:
		energy = np.mean(solver.free_energy_density())
		vortices = solver.find_vortex_cores().shape[0]
		print(f"step={step:5d}  <f>={energy:.6f}  vortices={vortices}")


def _try_plot(sim: AbrikosovLatticeSimulation) -> None:
	try:
		import matplotlib.pyplot as plt
	except ImportError as exc:  # pragma: no cover - optional dependency
		raise RuntimeError("Matplotlib is required for plotting") from exc

	fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
	magnitude = sim.order_parameter_magnitude()
	axes[0].set_title("|psi|")
	im0 = axes[0].imshow(magnitude, origin="lower", extent=(0, sim.length_x, 0, sim.length_y), vmin=0.0, vmax=1.0)
	fig.colorbar(im0, ax=axes[0])
	axes[0].set_xlabel("x")
	axes[0].set_ylabel("y")

	phase = np.angle(sim.order_parameter())
	axes[1].set_title("phase psi")
	im1 = axes[1].imshow(phase, origin="lower", extent=(0, sim.length_x, 0, sim.length_y), cmap="twilight")
	fig.colorbar(im1, ax=axes[1])
	axes[1].set_xlabel("x")
	axes[1].set_ylabel("y")

	sf = np.log10(sim.structure_factor() + 1e-12)
	axes[2].set_title("log10 structure factor")
	im2 = axes[2].imshow(sf, origin="lower")
	fig.colorbar(im2, ax=axes[2])

	B = sim.magnetic_field_map()
	axes[3].set_title("B field")
	im3 = axes[3].imshow(B, origin="lower", extent=(0, sim.length_x, 0, sim.length_y), cmap="RdBu_r", vmin=0, vmax=max([np.max(B), 0.2]))
	fig.colorbar(im3, ax=axes[3])
	axes[3].set_xlabel("x")
	axes[3].set_ylabel("y")
	plt.show()
	print(f"磁场的范围{np.min(B), np.max(B)}")
	print(f"磁通量{np.mean(B)*sim.length_x*sim.length_y/(2.0 * np.pi)}")
	print(f"平均|psi|={np.mean(magnitude)}")


def run_example() -> None:
	config = SimulationConfig(
		grid_shape=(100, 100),
		sample_length=(20.0, 20.0),
		dt=0.004,
		applied_field=(2.0 * np.pi * 24.0) / (20.0 * 20.0),
		noise_strength=0.15,
		seed=2024,
		steps=400000,
		save_every=500,
		psi_output_pattern="outputs/psi_{step:06d}.npz",
		kappa=3.0,
		sigma=40.0*3.0**2 ,
		step_noise_strength=0.0,
	)
	solver = AbrikosovLatticeSimulation(config)
	solver.run(callback=_default_callback)

	vortex_positions = solver.find_vortex_cores()
	print(f"identified {len(vortex_positions)} vortices")
	if len(vortex_positions) > 0:
		print("sample vortex coordinates (x, y):")
		print(vortex_positions[: min(18, len(vortex_positions))])

	try:
		_try_plot(solver)
	except RuntimeError as exc:
		print(exc)

if __name__ == "__main__":
	run_example()
