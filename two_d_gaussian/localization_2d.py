
import os
from typing import Any, List

import h5py  # This package is used to store a dict, with each value being a NumPy array.
import numpy as np
import taichi as ti
import taichi.math as tm


def localize_2D(
    subregions,  # 第1个轴是subregion编号
    coordinates,  # 第1个轴是subregion编号
    PSFSigma_initial: float = 2.0,  # Initial Sigma for 2D Gaussian PSF
    cost_change_threshold=1e-6,
    niter=200,
    learning_rates=[10, 1, 0.01, 0.01, 0.1],    # learning rate for [I,bg,x0,y0,PSFsigma2]
    taichi_arch: str = "gpu"
):
    ti.init(arch=ti.gpu if taichi_arch == "gpu" else ti.cpu)
    # ti.init(arch=ti.cpu)
    # Unpack learning rates into separate scalars so we don't index Taichi Exprs inside kernels.
    lr_I, lr_bg, lr_x0, lr_y0, lr_sigma2 = learning_rates
    '''obtain the shape of the coefficients'''
    N_subregions = subregions.shape[0]  # number of subregions
    boxsz = subregions.shape[1]  # size of the subregion

    '''define the ADAM gradient descent parameters'''
    n_field = ti.field(ti.i32, shape=())
    beta_1 = 0.9
    beta_2 = 0.999
    eps = 1e-8
    # biased first moments
    m_variable: Any = ti.Vector.field(5, dtype=ti.f32, shape=N_subregions)
    # biased second raw moments
    v_variable: Any = ti.Vector.field(5, dtype=ti.f32, shape=N_subregions)
    # Initialize m and v
    m_variable.fill(0)
    v_variable.fill(0)
    # parrallelize the gradient descent of localization
    # create Adams-Bashforth gradient descent momentums and parameters
    subregions_field = ti.field(ti.f32, shape=(N_subregions, boxsz, boxsz))
    coordinates_field = ti.field(ti.i32, shape=(N_subregions, 2))

    subregions_field.from_numpy(subregions)
    coordinates_field.from_numpy(coordinates)

    x0_field = ti.field(ti.f32, shape=(N_subregions,))
    y0_field = ti.field(ti.f32, shape=(N_subregions,))
    LLR_field = ti.field(ti.f32, shape=(N_subregions,))
    cost_field = ti.field(ti.f32, shape=(N_subregions,))
    background_field = ti.field(ti.f32, shape=(N_subregions))
    intensity_field = ti.field(ti.f32, shape=(N_subregions))
    PSFSigma2_field = ti.field(ti.f32, shape=(N_subregions))   # PSF sigma squared

    @ti.func
    def gaussian(x, y, locx, locy, PSFSigma2):
        return tm.exp(-((x - locx)**2 + (y - locy)**2) / (2 * PSFSigma2)) / (2 * tm.pi * PSFSigma2)

    @ti.func
    def cost_SMLM_ti(subregion_id):
        """
        Compute the cost function for one subregion
        subregion_id is the index of the subregion
        """
        cost = 0.0
        LLR = 0.0
        dcdI = 0.0
        dcdbg = 0.0
        dcdx0 = 0.0
        dcdy0 = 0.0
        dcdPSFSigma2 = 0.0

        for i in range(boxsz):
            for j in range(boxsz):
                # Compute the model camera value
                psf = gaussian(i, j, x0_field[subregion_id], y0_field[subregion_id], PSFSigma2_field[subregion_id])
                model_camera = intensity_field[subregion_id] * psf + background_field[subregion_id]
                model_camera = ti.max(model_camera, 1e-10)
                # Get the data camera value
                data_camera = subregions_field[subregion_id, i, j]
                # Compute the cost function
                cost += model_camera-data_camera*tm.log(model_camera)       # negative log-likelihood function

                # log-likelihood ratio between cost(model_camera) and cost(data_camera)
                LLR += -2*data_camera-model_camera+data_camera*tm.log(model_camera/data_camera)
                # Compute the gradients
                dcdI += (model_camera-data_camera)/model_camera*psf
                dcdbg += (model_camera-data_camera)/model_camera
                dcdx0 += (1 - data_camera/model_camera) * \
                    intensity_field[subregion_id]*psf*(i-x0_field[subregion_id])/PSFSigma2_field[subregion_id]
                dcdy0 += (1 - data_camera/model_camera) * \
                    intensity_field[subregion_id]*psf*(j-y0_field[subregion_id])/PSFSigma2_field[subregion_id]
                dcdPSFSigma2 += (1 - data_camera/model_camera)*intensity_field[subregion_id]*psf*(((i-x0_field[subregion_id]) ** 2 + (
                    j-y0_field[subregion_id]) ** 2) / (2 * PSFSigma2_field[subregion_id] ** 2) - 1 / PSFSigma2_field[subregion_id])

        return cost, LLR, dcdI, dcdbg,  dcdx0, dcdy0, dcdPSFSigma2

    @ti.kernel
    def initialize_fields_ti(initialize_intensity_and_background: bool):
        for subregion_id in range(N_subregions):
            sum_value = 0.0
            mass_center_x = 0.0
            mass_center_y = 0.0

            for i in ti.static(range(boxsz)):
                for j in ti.static(range(boxsz)):
                    sum_value += subregions_field[subregion_id, i, j]
                    mass_center_x += subregions_field[subregion_id, i, j] * i
                    mass_center_y += subregions_field[subregion_id, i, j] * j

            background_field[subregion_id] = (subregions_field[subregion_id, 0, 0] + subregions_field[subregion_id, boxsz - 1, 0] +
                                              subregions_field[subregion_id, boxsz - 1, boxsz - 1] + subregions_field[subregion_id, 0, boxsz - 1])/4
            # background_field[k] = 10
            # intensity_field[k] = 250
            # background_field[k] = min_value
            intensity_field[subregion_id] = sum_value - background_field[subregion_id] * boxsz * boxsz
            x0_field[subregion_id] = mass_center_x / sum_value
            y0_field[subregion_id] = mass_center_y / sum_value
            PSFSigma2_field[subregion_id] = PSFSigma_initial ** 2

    @ti.kernel
    def gradient_descent_ti() -> ti.f32:  # type: ignore
        total_cost_change = 0.0
        # Loop over all subregions
        for subregion_id in range(N_subregions):
            # Store old values
            old_cost = cost_field[subregion_id]
            # Compute the cost and the gradients with respect to each parameter.
            cost, LLR, dcdI, dcdbg, dcdx0, dcdy0, dcdPSFSigma2 = cost_SMLM_ti(subregion_id)

            # Update biased first moment estimates for each parameter.
            m_variable[subregion_id][0] = beta_1 * m_variable[subregion_id][0] + (1 - beta_1) * dcdI
            m_variable[subregion_id][1] = beta_1 * m_variable[subregion_id][1] + (1 - beta_1) * dcdbg
            m_variable[subregion_id][2] = beta_1 * m_variable[subregion_id][2] + (1 - beta_1) * dcdx0
            m_variable[subregion_id][3] = beta_1 * m_variable[subregion_id][3] + (1 - beta_1) * dcdy0
            m_variable[subregion_id][4] = beta_1 * m_variable[subregion_id][4] + (1 - beta_1) * dcdPSFSigma2

            # Update biased second raw moment estimates for each parameter.
            v_variable[subregion_id][0] = beta_2 * v_variable[subregion_id][0] + (1 - beta_2) * dcdI * dcdI
            v_variable[subregion_id][1] = beta_2 * v_variable[subregion_id][1] + (1 - beta_2) * dcdbg * dcdbg
            v_variable[subregion_id][2] = beta_2 * v_variable[subregion_id][2] + (1 - beta_2) * dcdx0 * dcdx0
            v_variable[subregion_id][3] = beta_2 * v_variable[subregion_id][3] + (1 - beta_2) * dcdy0 * dcdy0
            v_variable[subregion_id][4] = beta_2 * v_variable[subregion_id][4] + \
                (1 - beta_2) * dcdPSFSigma2 * dcdPSFSigma2

            # Bias correction using the current iteration number stored in n_field.
            # Here, n_field[None] returns the single iteration count stored in the global field.
            inv_m_corr = 1 - beta_1 ** (n_field[None] + 1)
            inv_v_corr = 1 - beta_2 ** (n_field[None] + 1)
            m_hat0 = m_variable[subregion_id][0] / inv_m_corr
            m_hat1 = m_variable[subregion_id][1] / inv_m_corr
            m_hat2 = m_variable[subregion_id][2] / inv_m_corr
            m_hat3 = m_variable[subregion_id][3] / inv_m_corr
            m_hat4 = m_variable[subregion_id][4] / inv_m_corr
            v_hat0 = v_variable[subregion_id][0] / inv_v_corr
            v_hat1 = v_variable[subregion_id][1] / inv_v_corr
            v_hat2 = v_variable[subregion_id][2] / inv_v_corr
            v_hat3 = v_variable[subregion_id][3] / inv_v_corr
            v_hat4 = v_variable[subregion_id][4] / inv_v_corr

            # Update the parameters using the Adam update rule with scalar learning rates.
            intensity_field[subregion_id] -= lr_I * m_hat0 / (ti.sqrt(v_hat0) + eps)
            background_field[subregion_id] -= lr_bg * m_hat1 / (ti.sqrt(v_hat1) + eps)
            x0_field[subregion_id] -= lr_x0 * m_hat2 / (ti.sqrt(v_hat2) + eps)
            y0_field[subregion_id] -= lr_y0 * m_hat3 / (ti.sqrt(v_hat3) + eps)
            PSFSigma2_field[subregion_id] -= lr_sigma2 * m_hat4 / (ti.sqrt(v_hat4) + eps)
            PSFSigma2_field[subregion_id] = ti.max(PSFSigma2_field[subregion_id], 1e-6)
            # Compute the cost function
            cost_field[subregion_id] = cost
            LLR_field[subregion_id] = LLR

            # Compute metrics
            total_cost_change += ti.abs(cost - old_cost)
        return total_cost_change / N_subregions

    def taichi_to_numpy():
        # convert the fields to numpy arrays
        I_numpy = intensity_field.to_numpy()
        bg_numpy = background_field.to_numpy()
        x0_numpy = x0_field.to_numpy()
        y0_numpy = y0_field.to_numpy()
        PSFSigma_numpy = np.sqrt(PSFSigma2_field.to_numpy())
        LLR_numpy = LLR_field.to_numpy()

        sublocalizations = np.array([x0_numpy, y0_numpy]).T
        # the x and y are swapped due to the image coordinate system difference
        localizations = np.array([x0_numpy, y0_numpy]).T + coordinates

        result = {'intensities': I_numpy,
                  'sublocalizations': sublocalizations,
                  'localizations': localizations,
                  'background': bg_numpy,
                  'loglikelihood_ratio': LLR_numpy,
                  'PSF_sigma': PSFSigma_numpy
                  }
        return result
    initialize_fields_ti(True)

    max_iter = niter  # Safety maximum iterations
    n = 0
    while n < max_iter:  # Main loop
        n_field[None] = n
        avg_cost_change = gradient_descent_ti()

        if avg_cost_change < cost_change_threshold:
            print(f"Converged after {n} iterations with cost change {avg_cost_change}")
            break
        n += 1

    result = taichi_to_numpy()
    ti.reset()

    return result
