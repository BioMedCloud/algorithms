from typing import List
import numpy as np
import taichi as ti
import taichi.math as tm
import os
import h5py  # This package is used to store a dict, with each value being a NumPy array.

def find_best_k_and_b(v1, v2):  # 找到 k 和 b 使得 v1 - (k v2 + b) 的2范数最小。支持多个向量一起处理，只有最后一个维度被视为向量维度
    c_kk = np.sum(v2 ** 2, axis=-1)
    c_kb = 2 * np.sum(v2, axis=-1)
    c_bb = v1.shape[-1]
    c_k = -2 * np.sum(v1 * v2, axis=-1)
    c_b = -2 * np.sum(v1, axis=-1)
    # print(c_kk, c_kb, c_bb, c_k, c_b)

    k = -((2 * c_bb * c_k - c_b * c_kb) / (-c_kb ** 2 + 4 * c_bb * c_kk))
    b = -((c_k * c_kb - 2 * c_b * c_kk) / (c_kb ** 2 - 4 * c_bb * c_kk))

    return k, b

def get_z_initial_guess(psf_p1, psf_p2, subregions_p1, subregions_p2, sample_every=1):
    assert len(psf_p1.shape) == 3
    assert len(psf_p2.shape) == 3
    assert len(subregions_p1.shape) == 3
    assert len(subregions_p2.shape) == 3

    subregions_shape = subregions_p1.shape
    indices = np.arange(len(subregions_p1), dtype=int)
    mse_min = None
    subregions_p1 = subregions_p1.reshape((1, subregions_p1.shape[0], -1))
    subregions_p2 = subregions_p2.reshape((1, subregions_p2.shape[0], -1))
    for i in range(psf_p1.shape[1] - subregions_shape[1] + 1):  # 尝试不同平移
        for j in range(psf_p1.shape[2] - subregions_shape[2] + 1):
            psf_p1_cut = psf_p1[::sample_every, i + np.arange(subregions_shape[1], dtype=int)][:, :, j + np.arange(subregions_shape[2], dtype=int)]
            psf_p2_cut = psf_p2[::sample_every, i + np.arange(subregions_shape[1], dtype=int)][:, :, j + np.arange(subregions_shape[2], dtype=int)]

            psf_p1_cut = psf_p1_cut.reshape((psf_p1_cut.shape[0], 1, -1))
            psf_p2_cut = psf_p2_cut.reshape((psf_p2_cut.shape[0], 1, -1))

            mse = []
            k_1, b_1 = find_best_k_and_b(subregions_p1, psf_p1_cut)
            mse.append(np.sum((subregions_p1 - (k_1[:, :, np.newaxis] * psf_p1_cut + b_1[:, :, np.newaxis])) ** 2, axis=-1))
            k_2, b_2 = find_best_k_and_b(subregions_p2, psf_p2_cut)
            mse.append(np.sum((subregions_p2 - (k_2[:, :, np.newaxis] * psf_p2_cut + b_2[:, :, np.newaxis])) ** 2, axis=-1))
            mse = mse[0] + mse[1]

            result_new = np.argmin(mse, axis=0)
            mse_min_new = mse[result_new, indices]
            k_1 = k_1[result_new, indices]
            b_1 = b_1[result_new, indices]
            k_2 = k_2[result_new, indices]
            b_2 = b_2[result_new, indices]
            if mse_min is None:
                mse_min = mse_min_new
                result = result_new
                result_k_1 = k_1
                result_b_1 = b_1
                result_k_2 = k_2
                result_b_2 = b_2
            else:
                mask = mse_min_new < mse_min
                result[mask] = result_new[mask]
                result_k_1[mask] = k_1[mask]
                result_b_1[mask] = b_1[mask]
                result_k_2[mask] = k_2[mask]
                result_b_2[mask] = b_2[mask]
                mse_min = np.minimum(mse_min, mse_min_new)

    return result * sample_every, result_k_1, result_b_1, result_k_2, result_b_2

def localize_2D(
    subregions,  # 第1个轴是subregion编号
    coordinates,  # 第1个轴是subregion编号
    PSFSigma_initial = 2,   #Initial Sigma for 2D Gaussian PSF
    sCMOS_noise_factor = None,
    cost_change_threshold=1e-6,
    niter=200,
    learning_rates=[10, 1, 0.01, 0.01, 0.1],    # learning rate for [I,bg,x0,y0,PSFsigma2]
    ):
    ti.init(arch=ti.gpu)
    '''obtain the shape of the coefficients''' 
    N_subregions = subregions.shape[0]  # number of subregions
    boxsz = subregions.shape[1]  # size of the subregion

    '''define the ADAM gradient descent parameters'''
    n_field = ti.field(ti.i32, shape=())
    beta_1 = 0.9
    beta_2 = 0.999
    eps = 1e-8
    # biased first moments
    m_variable = ti.Vector.field(5, dtype=ti.f32, shape=N_subregions)
    # biased second raw moments
    v_variable = ti.Vector.field(5, dtype=ti.f32, shape=N_subregions)
    # Initialize m and v
    m_variable.fill(0)
    v_variable.fill(0)
    # parrallelize the gradient descent of localization
    # create Adams-Bashforth gradient descent momentums and parameters
    learning_rates = ti.Vector(learning_rates)
    
    subregions_field = ti.field(ti.f32, shape=(N_subregions, boxsz, boxsz))
    coordinates_field = ti.field(ti.i32, shape=(N_subregions, 2))    

    sCMOS_noise_factor_field = ti.field(ti.f32, shape=(N_subregions, boxsz, boxsz))
    subregions_field.from_numpy(subregions)
    coordinates_field.from_numpy(coordinates)
    sCMOS_noise_factor_field.from_numpy(sCMOS_noise_factor)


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
                model_camera = intensity_field[subregion_id] * psf + background_field[subregion_id] + sCMOS_noise_factor_field[subregion_id, i, j]
                model_camera = ti.max(model_camera, 1e-10)
                # Get the data camera value
                data_camera = subregions_field[subregion_id, i, j] + sCMOS_noise_factor_field[subregion_id, i, j]
                # Compute the cost function
                cost += model_camera-data_camera*tm.log(model_camera)       # negative log-likelihood function

                LLR += -2*data_camera-model_camera+data_camera*tm.log(model_camera/data_camera)   # log-likelihood ratio between cost(model_camera) and cost(data_camera)
                # Compute the gradients
                dcdI += (model_camera-data_camera)/model_camera*psf
                dcdbg += (model_camera-data_camera)/model_camera
                dcdx0 +=  (1 - data_camera/model_camera)*intensity_field[subregion_id]*psf*(i-x0_field[subregion_id])/PSFSigma2_field[subregion_id]
                dcdy0 +=  (1 - data_camera/model_camera)*intensity_field[subregion_id]*psf*(j-y0_field[subregion_id])/PSFSigma2_field[subregion_id]
                dcdPSFSigma2 +=  (1 - data_camera/model_camera)*intensity_field[subregion_id]*psf*(((i-x0_field[subregion_id]) ** 2 + (j-y0_field[subregion_id]) ** 2) / (2 * PSFSigma2_field[subregion_id] ** 2) - 1 / PSFSigma2_field[subregion_id])   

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
            
              
            background_field[subregion_id] = (subregions_field[subregion_id, 0, 0] + subregions_field[subregion_id, boxsz - 1, 0] + subregions_field[subregion_id, boxsz - 1, boxsz - 1] + subregions_field[subregion_id, 0, boxsz - 1])/4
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
            v_variable[subregion_id][4] = beta_2 * v_variable[subregion_id][4] + (1 - beta_2) * dcdPSFSigma2 * dcdPSFSigma2 

            # Bias correction using the current iteration number stored in n_field.
            # Here, n_field[None] returns the single iteration count stored in the global field.
            m_variable_hat = m_variable[subregion_id] / (1 - beta_1 ** (n_field[None] + 1))
            v_variable_hat = v_variable[subregion_id] / (1 - beta_2 ** (n_field[None] + 1))

            # Update the parameters using the Adam update rule.
            intensity_field[subregion_id] -= learning_rates[0] * m_variable_hat[0] / (ti.sqrt(v_variable_hat[0]) + eps)
            background_field[subregion_id] -= learning_rates[1] * m_variable_hat[1] / (ti.sqrt(v_variable_hat[1]) + eps)
            x0_field[subregion_id] -= learning_rates[2] * m_variable_hat[2] / (ti.sqrt(v_variable_hat[2]) + eps)
            y0_field[subregion_id] -= learning_rates[3] * m_variable_hat[3] / (ti.sqrt(v_variable_hat[3]) + eps)
            PSFSigma2_field[subregion_id] -= learning_rates[4] * m_variable_hat[4] / (ti.sqrt(v_variable_hat[4]) + eps)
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
        localizations = np.array([x0_numpy, y0_numpy]).T + coordinates      # the x and y are swapped due to the image coordinate system difference
        
        result = {'intensities': I_numpy,
                    'sublocalizations': sublocalizations,
                    'localizations': localizations,
                    'background': bg_numpy,
                    'loglikelihood_ratio': LLR_numpy,
                    'PSF_sigma':PSFSigma_numpy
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

def localize_anisotropic(
    subregions,  # 第1个轴是subregion编号
    coordinates,  # 第1个轴是subregion编号
    PSFSigma_initial = 2,   #Initial Sigma for 2D Gaussian PSF for both x, y
    sCMOS_noise_factor = None,
    cost_change_threshold=1e-6,
    niter=200,
    learning_rates=[10, 1, 0.01, 0.01, 0.1, 0.1],    # learning rate for [I,bg,x0,y0,PSFsigma2_x, PSFsigma2_y]
    ):

    if sCMOS_noise_factor is None:
        sCMOS_noise_factor = np.zeros_like(subregions, dtype=np.float32)
    else:
        sCMOS_noise_factor = np.asarray(sCMOS_noise_factor, dtype=np.float32)
    
    ti.init(arch=ti.gpu)
    '''obtain the shape of the coefficients''' 
    N_subregions = subregions.shape[0]  # number of subregions
    boxsz = subregions.shape[1]  # size of the subregion

    '''define the ADAM gradient descent parameters'''
    n_field = ti.field(ti.i32, shape=())
    beta_1 = 0.9
    beta_2 = 0.999
    eps = 1e-8
    # biased first moments
    m_variable = ti.Vector.field(6, dtype=ti.f32, shape=N_subregions)
    # biased second raw moments
    v_variable = ti.Vector.field(6, dtype=ti.f32, shape=N_subregions)
    # Initialize m and v
    m_variable.fill(0)
    v_variable.fill(0)
    # parrallelize the gradient descent of localization
    # create Adams-Bashforth gradient descent momentums and parameters
    learning_rates = ti.Vector(learning_rates, dt=ti.f32)
    
    subregions_field = ti.field(ti.f32, shape=(N_subregions, boxsz, boxsz))
    coordinates_field = ti.field(ti.i32, shape=(N_subregions, 2))    

    sCMOS_noise_factor_field = ti.field(ti.f32, shape=(N_subregions, boxsz, boxsz))
    subregions_field.from_numpy(subregions)
    coordinates_field.from_numpy(coordinates)
    sCMOS_noise_factor_field.from_numpy(sCMOS_noise_factor)


    x0_field = ti.field(ti.f32, shape=(N_subregions,))
    y0_field = ti.field(ti.f32, shape=(N_subregions,))
    LLR_field = ti.field(ti.f32, shape=(N_subregions,))
    cost_field = ti.field(ti.f32, shape=(N_subregions,))
    background_field = ti.field(ti.f32, shape=(N_subregions))
    intensity_field = ti.field(ti.f32, shape=(N_subregions))
    PSFSigma2_x_field = ti.field(ti.f32, shape=(N_subregions))   # PSF sigma squared
    PSFSigma2_y_field = ti.field(ti.f32, shape=(N_subregions))   # PSF sigma squared

    @ti.func
    def gaussian(x, y, locx, locy, PSFSigma2_x, PSFSigma2_y):
        return tm.exp(-((x - locx)**2 / PSFSigma2_x + (y - locy)**2 / PSFSigma2_y) / 2) / (2 * tm.pi * tm.sqrt(PSFSigma2_x * PSFSigma2_y))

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
        dcdPSFSigma2_x = 0.0
        dcdPSFSigma2_y = 0.0
        
        for i in range(boxsz):
            for j in range(boxsz):
                # Compute the model camera value
                psf = gaussian(i, j, x0_field[subregion_id], y0_field[subregion_id], PSFSigma2_x_field[subregion_id], PSFSigma2_y_field[subregion_id])
                model_camera = intensity_field[subregion_id] * psf + background_field[subregion_id] + sCMOS_noise_factor_field[subregion_id, i, j]
                model_camera = ti.max(model_camera, 1e-10)
                # Get the data camera value
                data_camera = subregions_field[subregion_id, i, j] + sCMOS_noise_factor_field[subregion_id, i, j]
                # Compute the cost function
                cost += model_camera-data_camera*tm.log(model_camera)       # negative log-likelihood function
                data_safe = ti.max(data_camera, 1e-10)
                LLR += -2*data_safe - model_camera + data_safe * tm.log(model_camera / data_safe)
                # Compute the gradients
                dcdI += (model_camera-data_camera)/model_camera*psf
                dcdbg += (model_camera-data_camera)/model_camera
                dcdx0 +=  (1 - data_camera/model_camera)*intensity_field[subregion_id]*psf*(i-x0_field[subregion_id])/PSFSigma2_x_field[subregion_id]
                dcdy0 +=  (1 - data_camera/model_camera)*intensity_field[subregion_id]*psf*(j-y0_field[subregion_id])/PSFSigma2_y_field[subregion_id]
                dcdPSFSigma2_x +=  (1 - data_camera/model_camera)*intensity_field[subregion_id]*psf*((i-x0_field[subregion_id]) ** 2 / (2 * PSFSigma2_x_field[subregion_id] ** 2) - 0.5 / PSFSigma2_x_field[subregion_id])   
                dcdPSFSigma2_y +=  (1 - data_camera/model_camera)*intensity_field[subregion_id]*psf*((j-y0_field[subregion_id]) ** 2 / (2 * PSFSigma2_y_field[subregion_id] ** 2) - 0.5 / PSFSigma2_y_field[subregion_id])  
        
        return cost, LLR, dcdI, dcdbg,  dcdx0, dcdy0, dcdPSFSigma2_x, dcdPSFSigma2_y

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
            
              
            background_field[subregion_id] = (subregions_field[subregion_id, 0, 0] + subregions_field[subregion_id, boxsz - 1, 0] + subregions_field[subregion_id, boxsz - 1, boxsz - 1] + subregions_field[subregion_id, 0, boxsz - 1])/4
            # background_field[k] = 10
            # intensity_field[k] = 250
            # background_field[k] = min_value
            intensity_field[subregion_id] = sum_value - background_field[subregion_id] * boxsz * boxsz
            x0_field[subregion_id] = mass_center_x / sum_value
            y0_field[subregion_id] = mass_center_y / sum_value            
            PSFSigma2_x_field[subregion_id] = PSFSigma_initial ** 2
            PSFSigma2_y_field[subregion_id] = PSFSigma_initial ** 2

    @ti.kernel
    def gradient_descent_ti() -> ti.f32:  # type: ignore
        total_cost_change = 0.0
        # Loop over all subregions
        for subregion_id in range(N_subregions):
            # Store old values
            old_cost = cost_field[subregion_id]
            # Compute the cost and the gradients with respect to each parameter.
            cost, LLR, dcdI, dcdbg,  dcdx0, dcdy0, dcdPSFSigma2_x, dcdPSFSigma2_y = cost_SMLM_ti(subregion_id)
            
            # Update biased first moment estimates for each parameter.
            m_variable[subregion_id][0] = beta_1 * m_variable[subregion_id][0] + (1 - beta_1) * dcdI
            m_variable[subregion_id][1] = beta_1 * m_variable[subregion_id][1] + (1 - beta_1) * dcdbg
            m_variable[subregion_id][2] = beta_1 * m_variable[subregion_id][2] + (1 - beta_1) * dcdx0
            m_variable[subregion_id][3] = beta_1 * m_variable[subregion_id][3] + (1 - beta_1) * dcdy0
            m_variable[subregion_id][4] = beta_1 * m_variable[subregion_id][4] + (1 - beta_1) * dcdPSFSigma2_x
            m_variable[subregion_id][5] = beta_1 * m_variable[subregion_id][5] + (1 - beta_1) * dcdPSFSigma2_y

            # Update biased second raw moment estimates for each parameter.
            v_variable[subregion_id][0] = beta_2 * v_variable[subregion_id][0] + (1 - beta_2) * dcdI * dcdI
            v_variable[subregion_id][1] = beta_2 * v_variable[subregion_id][1] + (1 - beta_2) * dcdbg * dcdbg
            v_variable[subregion_id][2] = beta_2 * v_variable[subregion_id][2] + (1 - beta_2) * dcdx0 * dcdx0
            v_variable[subregion_id][3] = beta_2 * v_variable[subregion_id][3] + (1 - beta_2) * dcdy0 * dcdy0
            v_variable[subregion_id][4] = beta_2 * v_variable[subregion_id][4] + (1 - beta_2) * dcdPSFSigma2_x * dcdPSFSigma2_x 
            v_variable[subregion_id][5] = beta_2 * v_variable[subregion_id][5] + (1 - beta_2) * dcdPSFSigma2_y * dcdPSFSigma2_y 

            # Bias correction using the current iteration number stored in n_field.
            # Here, n_field[None] returns the single iteration count stored in the global field.
            m_variable_hat = m_variable[subregion_id] / (1 - beta_1 ** (n_field[None] + 1))
            v_variable_hat = v_variable[subregion_id] / (1 - beta_2 ** (n_field[None] + 1))

            # Update the parameters using the Adam update rule.
            intensity_field[subregion_id] -= learning_rates[0] * m_variable_hat[0] / (ti.sqrt(v_variable_hat[0]) + eps)
            background_field[subregion_id] -= learning_rates[1] * m_variable_hat[1] / (ti.sqrt(v_variable_hat[1]) + eps)
            x0_field[subregion_id] -= learning_rates[2] * m_variable_hat[2] / (ti.sqrt(v_variable_hat[2]) + eps)
            y0_field[subregion_id] -= learning_rates[3] * m_variable_hat[3] / (ti.sqrt(v_variable_hat[3]) + eps)
            PSFSigma2_x_field[subregion_id] -= learning_rates[4] * m_variable_hat[4] / (ti.sqrt(v_variable_hat[4]) + eps)
            PSFSigma2_x_field[subregion_id] = ti.max(PSFSigma2_x_field[subregion_id], 1e-6)
            PSFSigma2_y_field[subregion_id] -= learning_rates[5] * m_variable_hat[5] / (ti.sqrt(v_variable_hat[5]) + eps)
            PSFSigma2_y_field[subregion_id] = ti.max(PSFSigma2_y_field[subregion_id], 1e-6)                        # Compute the cost function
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
        PSFSigma_x_numpy = np.sqrt(PSFSigma2_x_field.to_numpy())
        PSFSigma_y_numpy = np.sqrt(PSFSigma2_y_field.to_numpy())
        LLR_numpy = LLR_field.to_numpy()

        sublocalizations = np.array([x0_numpy, y0_numpy]).T
        localizations = np.array([x0_numpy, y0_numpy]).T + coordinates      # the x and y are swapped due to the image coordinate system difference
        
        result = {'intensities': I_numpy,
                    'sublocalizations': sublocalizations,
                    'localizations': localizations,
                    'background': bg_numpy,
                    'loglikelihood_ratio': LLR_numpy,
                    'PSF_sigma_x':PSFSigma_x_numpy,
                    'PSF_sigma_y':PSFSigma_y_numpy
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

def localize_csp(
    subregions,  # 第1个轴是subregion编号
    coordinates,  # 第1个轴是subregion编号
    coeff,  # coefficients of the cubic spline fitting, the size is [64, # of zplanes, # of xpixels, # of ypixels] 
    z_initial_guess = None,
    sCMOS_noise_factor = None,
    cost_change_threshold=1e-6,
    niter=1000,
    learning_rates=[10, 1, 0.01, 0.01, 0.1]
    ):
    ti.init(arch=ti.gpu)

    '''obtain the shape of the coefficients''' 
    zrange, xrange, yrange = coeff.shape[-3:]  # obtain the shape of the coefficients
    N_subregions = subregions.shape[0]  # number of subregions
    subregion_size = subregions.shape[1]  # size of the subregion

    # center the emitter in the middle
    nz = zrange + 1
    nx = xrange + 1
    ny = yrange + 1

    mid_x0 = nx / 2.0
    mid_y0 = ny / 2.0
    mid_z0 = nz / 2.0


    mid_x = subregion_size/2
    mid_y = subregion_size/2 

    edge_count = 4 * subregion_size - 4     # number of pixels on the edge of the subregion    

    '''define the ADAM gradient descent parameters'''
    n_field = ti.field(ti.i32, shape=())
    beta_1 = 0.9
    beta_2 = 0.999
    eps = 1e-8
    # biased first moments
    m_variable = ti.Vector.field(5, dtype=ti.f32, shape=N_subregions)
    # biased second raw moments
    v_variable = ti.Vector.field(5, dtype=ti.f32, shape=N_subregions)
    # Initialize m and v
    m_variable.fill(0)
    v_variable.fill(0)
    # parrallelize the gradient descent of localization
    # create Adams-Bashforth gradient descent momentums and parameters
    learning_rates = ti.Vector(learning_rates)
    
    
    subregions_field = ti.field(ti.f32, shape=subregions.shape)
    subregions_field.from_numpy(subregions)

    sCMOS_noise_factor_field = ti.field(ti.f32, shape=subregions.shape)
    if sCMOS_noise_factor is None:
        sCMOS_noise_factor_field.fill(0)
    else:
        sCMOS_noise_factor_field.from_numpy(sCMOS_noise_factor.astype(np.float32))

    coeff_field = ti.field(ti.f32, shape=coeff.shape)
    coeff_field.from_numpy(coeff)

    intensity_field = ti.field(ti.f32, shape=(N_subregions,))
    background_field = ti.field(ti.f32, shape=(N_subregions,))
    x0_field = ti.field(ti.f32, shape=(N_subregions,))
    y0_field = ti.field(ti.f32, shape=(N_subregions,))
    z0_field = ti.field(ti.f32, shape=(N_subregions,))
    LLR_field = ti.field(ti.f32, shape=(N_subregions,))
    cost_field = ti.field(ti.f32, shape=(N_subregions,))
    if z_initial_guess is None:
        z0_field.fill(0)
    else:
        z0_field.from_numpy(z_initial_guess)

    @ti.func
    def eval_cubic_spline_ti(
        local_z,  # 0 ~ 1
        local_x,  # 0 ~ 1
        local_y,  # 0 ~ 1
        subregion_coeff
    ):
        """
        Evaluate a single-cell 3D cubic spline at the point (local_x, local_y, local_z).
        subregion_coeff: 1D container of length 64, storing the 64 polynomial coefficients.
        """
        # Precompute powers of x, y, z using Taichi vectors
        px = ti.Vector([1.0, local_x, local_x * local_x, local_x * local_x * local_x])
        py = ti.Vector([1.0, local_y, local_y * local_y, local_y * local_y * local_y])
        pz = ti.Vector([1.0, local_z, local_z * local_z, local_z * local_z * local_z])
        px_grad = ti.Vector([0, 1, 2*local_x, 3*local_x*local_x])
        py_grad = ti.Vector([0, 1, 2*local_y, 3*local_y*local_y])
        pz_grad = ti.Vector([0, 1, 2*local_z, 3*local_z*local_z])
        
        # Compute the value of the cubic spline
        spline_value = 0.0
        dspline_value_dx = 0.0
        dspline_value_dy = 0.0
        dspline_value_dz = 0.0 
                
        for alpha in range(4):
            for beta in range(4):
                for gamma in range(4):
                    index = alpha * 16 + beta * 4 + gamma
                    spline_value += subregion_coeff[index] * pz[alpha] * px[beta] * py[gamma]
                    dspline_value_dz += subregion_coeff[index] * pz_grad[alpha] * px[beta] * py[gamma]
                    dspline_value_dx += subregion_coeff[index] * pz[alpha] * px_grad[beta] * py[gamma]
                    dspline_value_dy += subregion_coeff[index] * pz[alpha] * px[beta] * py_grad[gamma]
                    
        return spline_value, dspline_value_dx, dspline_value_dy, dspline_value_dz   

    @ti.func
    def PSF_csp_ti(x, y, z, coeff_field: ti.template()):  # Use ti.template()
        """
        Evaluate PSF using passed-in coefficient field.
        """
        x0 = ti.cast(x, ti.i32)
        y0 = ti.cast(y, ti.i32)
        z0 = ti.cast(z, ti.i32)
        
        local_x = x - x0
        local_y = y - y0
        local_z = z - z0
        
        subregion_coeff = ti.Vector([0.0 for _ in range(64)])
        for i in range(64):
            subregion_coeff[i] = coeff_field[i, z0, x0, y0]
        
        psf_value, dpsf_dx, dpsf_dy, dpsf_dz = eval_cubic_spline_ti(
            local_z, local_x, local_y, subregion_coeff
        )
        
        return psf_value, dpsf_dx, dpsf_dy, dpsf_dz

    @ti.func
    def model_camera_ti(subregion_id, i, j):
        """
        Compute the model camera value at pixel (i, j) for a single point source at (x0, y0, z0) for the subregion_id
        i, j are the index of the camera
        subregion_id is the index of the subregion
        """    
        x = ti.cast(i, ti.f32)
        y = ti.cast(j, ti.f32)
        
        I = intensity_field[subregion_id]
        bg = background_field[subregion_id]
        x0 = x0_field[subregion_id]
        y0 = y0_field[subregion_id]
        z0 = z0_field[subregion_id]
        
        
        psf_value, dpsf_value_dx, dpsf_value_dy, dpsf_value_dz = PSF_csp_ti(
            x - mid_x + mid_x0 - x0,
            y - mid_y + mid_y0 - y0,
            mid_z0 - z0,  # 注意这里有个负号
            coeff_field
        )  
        

        # Compute the camera value
        model_camera = I * psf_value + bg + sCMOS_noise_factor_field[subregion_id, i, j]
        dmdI = psf_value   
        dmdbg = 1.0        
        dmdx0 = -I*dpsf_value_dx
        dmdy0 = -I*dpsf_value_dy
        dmdz0 = -I*dpsf_value_dz   

        return model_camera, dmdI, dmdbg, dmdx0, dmdy0, dmdz0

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
        dcdz0 = 0.0
        
        for i in range(subregion_size):
            for j in range(subregion_size):
                # Compute the model camera value
                model_camera, dmdI, dmdbg, dmdx0, dmdy0, dmdz0 = model_camera_ti(subregion_id, i, j)
                model_camera = ti.max(model_camera, 1e-10)

                # Get the data camera value
                data_camera = subregions_field[subregion_id, i, j] + sCMOS_noise_factor_field[subregion_id, i, j]

                # Compute the cost function
                cost += model_camera-data_camera*tm.log(model_camera)

                LLR += -2*(data_camera-model_camera+data_camera*tm.log(model_camera/data_camera))     # log-likelihood ratio between cost(model_camera) and cost(data_camera)    # log-likelihood ratio between cost(model_camera) and cost(data_camera)
                # Compute the gradients
                dcdI += (model_camera-data_camera)/model_camera*dmdI 
                dcdbg += (model_camera-data_camera)/model_camera*dmdbg
                dcdx0 += (model_camera-data_camera)/model_camera*dmdx0
                dcdy0 += (model_camera-data_camera)/model_camera*dmdy0
                dcdz0 += (model_camera-data_camera)/model_camera*dmdz0
        
        
        return cost, LLR, dcdI, dcdbg, dcdx0, dcdy0, dcdz0

    @ti.kernel
    def initialize_fields_ti(initialize_intensity_and_background: bool):
        for subregion_id in range(N_subregions):
            x0_field[subregion_id] = -0.5     
            y0_field[subregion_id] = -0.5
            # z0_field[subregion_id] = 0
            LLR_field[subregion_id] = 0
            cost_field[subregion_id] = 0

            if initialize_intensity_and_background:
                temp_total_photons = 0.0
                # Number of edge pixels in a square subregion:
                edge_pixels = ti.Vector([0.0 for _ in range(edge_count)])
                # id of the edge pixel
                idx = 0
                # Loop over all pixels in the subregion.
                for i in range(subregion_size):
                    for j in range(subregion_size):
                        val = subregions_field[subregion_id, i, j] 
                        temp_total_photons += val
                        # If on the border, store the value.
                        if i == 0 or i == subregion_size - 1 or j == 0 or j == subregion_size - 1:
                            edge_pixels[idx] = val
                            idx += 1

                # Sort the edge pixel values using bubble sort.
                # (For small arrays this is acceptable; for larger arrays consider a more efficient algorithm.)
                for i in range(edge_count):
                    for j in range(i + 1, edge_count):
                        if edge_pixels[i] > edge_pixels[j]:
                            tmp = edge_pixels[i]
                            edge_pixels[i] = edge_pixels[j]
                            edge_pixels[j] = tmp

                # The quarterly median is the middle element of the sorted edge pixels.
                quarterly_median = edge_pixels[edge_count // 4]
                background_field[subregion_id] = quarterly_median

                # Estimate the intensity by subtracting the background contribution.
                intensity_val = temp_total_photons - quarterly_median * subregion_size * subregion_size
                intensity_field[subregion_id] = tm.max(intensity_val, quarterly_median)

    @ti.kernel
    def gradient_descent_ti() -> ti.f32:  # type: ignore
        total_cost_change = 0.0
        # Loop over all subregions
        for subregion_id in range(N_subregions):
            # Store old values
            old_cost = cost_field[subregion_id]
            # Compute the cost and the gradients with respect to each parameter.
            cost, LLR, dcdI, dcdbg, dcdx0, dcdy0, dcdz0 = cost_SMLM_ti(subregion_id)
            
            # Update biased first moment estimates for each parameter.
            m_variable[subregion_id][0] = beta_1 * m_variable[subregion_id][0] + (1 - beta_1) * dcdI
            m_variable[subregion_id][1] = beta_1 * m_variable[subregion_id][1] + (1 - beta_1) * dcdbg
            m_variable[subregion_id][2] = beta_1 * m_variable[subregion_id][2] + (1 - beta_1) * dcdx0
            m_variable[subregion_id][3] = beta_1 * m_variable[subregion_id][3] + (1 - beta_1) * dcdy0
            m_variable[subregion_id][4] = beta_1 * m_variable[subregion_id][4] + (1 - beta_1) * dcdz0

            # Update biased second raw moment estimates for each parameter.
            v_variable[subregion_id][0] = beta_2 * v_variable[subregion_id][0] + (1 - beta_2) * dcdI * dcdI
            v_variable[subregion_id][1] = beta_2 * v_variable[subregion_id][1] + (1 - beta_2) * dcdbg * dcdbg
            v_variable[subregion_id][2] = beta_2 * v_variable[subregion_id][2] + (1 - beta_2) * dcdx0 * dcdx0
            v_variable[subregion_id][3] = beta_2 * v_variable[subregion_id][3] + (1 - beta_2) * dcdy0 * dcdy0
            v_variable[subregion_id][4] = beta_2 * v_variable[subregion_id][4] + (1 - beta_2) * dcdz0 * dcdz0

            # Bias correction using the current iteration number stored in n_field.
            # Here, n_field[None] returns the single iteration count stored in the global field.
            m_variable_hat = m_variable[subregion_id] / (1 - beta_1 ** (n_field[None] + 1))
            v_variable_hat = v_variable[subregion_id] / (1 - beta_2 ** (n_field[None] + 1))

            # Update the parameters using the Adam update rule.
            intensity_field[subregion_id] -= learning_rates[0] * m_variable_hat[0] / (ti.sqrt(v_variable_hat[0]) + eps)
            background_field[subregion_id] -= learning_rates[1] * m_variable_hat[1] / (ti.sqrt(v_variable_hat[1]) + eps)
            x0_field[subregion_id] -= learning_rates[2] * m_variable_hat[2] / (ti.sqrt(v_variable_hat[2]) + eps)
            y0_field[subregion_id] -= learning_rates[3] * m_variable_hat[3] / (ti.sqrt(v_variable_hat[3]) + eps)
            z0_field[subregion_id] -= learning_rates[4] * m_variable_hat[4] / (ti.sqrt(v_variable_hat[4]) + eps)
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
        z0_numpy = z0_field.to_numpy()
        LLR_numpy = LLR_field.to_numpy()

        sublocalizations = np.array([x0_numpy, y0_numpy, z0_numpy]).T
        localizations = np.array([x0_numpy, y0_numpy]).T + coordinates      # the x and y are swapped due to the image coordinate system difference
        localizations = np.array([localizations[:, 0], localizations[:, 1], z0_numpy]).T

        result = {'intensities': I_numpy,
                    'sublocalizations': sublocalizations,
                    'localizations': localizations,
                    'background': bg_numpy,
                    'loglikelihood_ratio': LLR_numpy,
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

def localize_csp_biplane(
    subregions_p1,  # 第1个轴是subregion编号
    subregions_p2,  # 第1个轴是subregion编号
    coordinates,  # 第1个轴是subregion编号
    subpixel_offsets, #第1个轴是subregion编号, (x,y) offset between p1 and affine transformed p1
    coeff_p1,  # coefficients of the cubic spline fitting, the size is [64, # of zplanes, # of xpixels, # of ypixels]
    coeff_p2,  # coefficients of the cubic spline fitting, the size is [64, # of zplanes, # of xpixels, # of ypixels]   
    z_initial_guess = None,
    sCMOS_noise_factor_p1 = None,
    sCMOS_noise_factor_p2 = None,
    cost_change_threshold=1e-6,
    niter=1000,
    learning_rates=[10, 1, 10, 1, 0.01, 0.01, 0.1],
    crossplane_difference_regularization=0,
    ):
    ti.init(arch=ti.gpu)
    '''obtain the shape of the coefficients''' 
    zrange, xrange, yrange = coeff_p1.shape[-3:]  # obtain the shape of the coefficients
    N_subregions = subregions_p1.shape[0]  # number of subregions
    subregion_size = subregions_p1.shape[1]  # size of the subregion

    # center the emitter in the middle
    nz = zrange + 1
    nx = xrange + 1
    ny = yrange + 1

    mid_x0 = nx / 2.0
    mid_y0 = ny / 2.0
    mid_z0 = nz / 2.0


    mid_x = subregion_size/2
    mid_y = subregion_size/2 

    edge_count = 4 * subregion_size - 4     # number of pixels on the edge of the subregion    

    '''define the ADAM gradient descent parameters'''
    n_field = ti.field(ti.i32, shape=())
    beta_1 = 0.9
    beta_2 = 0.999
    eps = 1e-8
    # biased first moments
    m_variable = ti.Vector.field(7, dtype=ti.f32, shape=N_subregions)
    # biased second raw moments
    v_variable = ti.Vector.field(7, dtype=ti.f32, shape=N_subregions)
    # Initialize m and v
    m_variable.fill(0)
    v_variable.fill(0)
    # parrallelize the gradient descent of localization
    # create Adams-Bashforth gradient descent momentums and parameters
    learning_rates = ti.Vector(learning_rates)
    
    
    subregions_p1_field = ti.field(ti.f32, shape=subregions_p1.shape)
    subregions_p1_field.from_numpy(subregions_p1)
    subregions_p2_field = ti.field(ti.f32, shape=subregions_p2.shape)
    subregions_p2_field.from_numpy(subregions_p2)
    sCMOS_noise_factor_p1_field = ti.field(ti.f32, shape=subregions_p1.shape)
    sCMOS_noise_factor_p1_field.from_numpy(sCMOS_noise_factor_p1)
    sCMOS_noise_factor_p2_field = ti.field(ti.f32, shape=subregions_p2.shape)
    sCMOS_noise_factor_p2_field.from_numpy(sCMOS_noise_factor_p2)

    coeff_p1_field = ti.field(ti.f32, shape=coeff_p1.shape)
    coeff_p1_field.from_numpy(coeff_p1)
    coeff_p2_field = ti.field(ti.f32, shape=coeff_p2.shape)
    coeff_p2_field.from_numpy(coeff_p2)

    subpixel_offsets_field = ti.field(ti.f32, shape=(N_subregions,2))
    subpixel_offsets_field.from_numpy(subpixel_offsets)

    intensity_p1_field = ti.field(ti.f32, shape=(N_subregions,))
    intensity_p2_field = ti.field(ti.f32, shape=(N_subregions,))
    background_p1_field = ti.field(ti.f32, shape=(N_subregions,))
    background_p2_field = ti.field(ti.f32, shape=(N_subregions,))
    x0_field = ti.field(ti.f32, shape=(N_subregions,))
    y0_field = ti.field(ti.f32, shape=(N_subregions,))
    z0_field = ti.field(ti.f32, shape=(N_subregions,))
    LLR_field = ti.field(ti.f32, shape=(N_subregions,))
    cost_field = ti.field(ti.f32, shape=(N_subregions,))
    if z_initial_guess is None:
        z0_field.fill(0)
    else:
        z0_field.from_numpy(z_initial_guess)

    @ti.func
    def eval_cubic_spline_ti(
        local_z,  # 0 ~ 1
        local_x,  # 0 ~ 1
        local_y,  # 0 ~ 1
        subregion_coeff
    ):
        """
        Evaluate a single-cell 3D cubic spline at the point (local_x, local_y, local_z).
        subregion_coeff: 1D container of length 64, storing the 64 polynomial coefficients.
        """
        # Precompute powers of x, y, z using Taichi vectors
        px = ti.Vector([1.0, local_x, local_x * local_x, local_x * local_x * local_x])
        py = ti.Vector([1.0, local_y, local_y * local_y, local_y * local_y * local_y])
        pz = ti.Vector([1.0, local_z, local_z * local_z, local_z * local_z * local_z])
        px_grad = ti.Vector([0, 1, 2*local_x, 3*local_x*local_x])
        py_grad = ti.Vector([0, 1, 2*local_y, 3*local_y*local_y])
        pz_grad = ti.Vector([0, 1, 2*local_z, 3*local_z*local_z])
        
        # Compute the value of the cubic spline
        spline_value = 0.0
        dspline_value_dx = 0.0
        dspline_value_dy = 0.0
        dspline_value_dz = 0.0 
                
        for alpha in range(4):
            for beta in range(4):
                for gamma in range(4):
                    index = alpha * 16 + beta * 4 + gamma
                    spline_value += subregion_coeff[index] * pz[alpha] * px[beta] * py[gamma]
                    dspline_value_dz += subregion_coeff[index] * pz_grad[alpha] * px[beta] * py[gamma]
                    dspline_value_dx += subregion_coeff[index] * pz[alpha] * px_grad[beta] * py[gamma]
                    dspline_value_dy += subregion_coeff[index] * pz[alpha] * px[beta] * py_grad[gamma]
                    
        return spline_value, dspline_value_dx, dspline_value_dy, dspline_value_dz   

    @ti.func
    def PSF_csp_ti(x, y, z, coeff_field: ti.template()):  # Use ti.template()
        """
        Evaluate PSF using passed-in coefficient field.
        """
        x0 = ti.cast(x, ti.i32)
        y0 = ti.cast(y, ti.i32)
        z0 = ti.cast(z, ti.i32)
        
        local_x = x - x0
        local_y = y - y0
        local_z = z - z0
        
        subregion_coeff = ti.Vector([0.0 for _ in range(64)])
        for i in range(64):
            subregion_coeff[i] = coeff_field[i, z0, x0, y0]
        
        psf_value, dpsf_dx, dpsf_dy, dpsf_dz = eval_cubic_spline_ti(
            local_z, local_x, local_y, subregion_coeff
        )
        
        return psf_value, dpsf_dx, dpsf_dy, dpsf_dz

    @ti.func
    def model_camera_ti(subregion_id, i, j):
        """
        Compute the model camera value at pixel (i, j) for a single point source at (x0, y0, z0) for the subregion_id
        i, j are the index of the camera
        subregion_id is the index of the subregion
        """    
        x = ti.cast(i, ti.f32)
        y = ti.cast(j, ti.f32)
        
        I_p1 = intensity_p1_field[subregion_id]
        I_p2 = intensity_p2_field[subregion_id]
        bg_p1 = background_p1_field[subregion_id]
        bg_p2 = background_p2_field[subregion_id]
        x0 = x0_field[subregion_id]
        y0 = y0_field[subregion_id]
        z0 = z0_field[subregion_id]
        
        # Compute the PSF value
        psf_value_p1, dpsf_value_dx_p1, dpsf_value_dy_p1, dpsf_value_dz_p1 = PSF_csp_ti(
            x - mid_x + mid_x0 - x0 + subpixel_offsets_field[subregion_id,0],
            y - mid_y + mid_y0 - y0 + subpixel_offsets_field[subregion_id,1],
            mid_z0 - z0,  # 注意这里有个负号
            coeff_p1_field
        )  
        
        psf_value_p2, dpsf_value_dx_p2, dpsf_value_dy_p2, dpsf_value_dz_p2 = PSF_csp_ti(
            x - mid_x + mid_x0 - x0,
            y - mid_y + mid_y0 - y0,
            mid_z0 - z0,  # 注意这里有个负号
            coeff_p2_field
        )  
        

        # Compute the camera value
        model_camera_p1 = I_p1 * psf_value_p1 + bg_p1 + sCMOS_noise_factor_p1_field[subregion_id, i, j]
        dmdI_p1 = psf_value_p1   
        dmdbg_p1 = 1.0        
        dmdx0_p1 = -I_p1*dpsf_value_dx_p1
        dmdy0_p1 = -I_p1*dpsf_value_dy_p1
        dmdz0_p1 = -I_p1*dpsf_value_dz_p1   

        model_camera_p2 = I_p2 * psf_value_p2 + bg_p2 + sCMOS_noise_factor_p2_field[subregion_id, i, j]
        dmdI_p2 = psf_value_p2
        dmdbg_p2 = 1.0
        dmdx0_p2 = -I_p2*dpsf_value_dx_p2
        dmdy0_p2 = -I_p2*dpsf_value_dy_p2
        dmdz0_p2 = -I_p2*dpsf_value_dz_p2
        
        
        return model_camera_p1, dmdI_p1, dmdbg_p1, dmdx0_p1, dmdy0_p1, dmdz0_p1, model_camera_p2, dmdI_p2, dmdbg_p2, dmdx0_p2, dmdy0_p2, dmdz0_p2

    @ti.func
    def cost_SMLM_ti(subregion_id):
        """
        Compute the cost function for one subregion
        subregion_id is the index of the subregion
        """    
        cost = 0.0
        LLR = 0.0
        dcdI_p1 = 0.0
        dcdI_p2 = 0.0
        dcdbg_p1 = 0.0
        dcdbg_p2 = 0.0
        dcdx0 = 0.0
        dcdy0 = 0.0
        dcdz0 = 0.0
        
        for i in range(subregion_size):
            for j in range(subregion_size):
                # Compute the model camera value
                model_camera_p1, dmdI_p1, dmdbg_p1, dmdx0_p1, dmdy0_p1, dmdz0_p1, model_camera_p2, dmdI_p2, dmdbg_p2, dmdx0_p2, dmdy0_p2, dmdz0_p2 = model_camera_ti(subregion_id, i, j)
                model_camera_p1 = ti.max(model_camera_p1, 1e-10)
                model_camera_p2 = ti.max(model_camera_p2, 1e-10)

                # Get the data camera value
                data_camera_p1 = subregions_p1_field[subregion_id, i, j] + sCMOS_noise_factor_p1_field[subregion_id, i, j]
                data_camera_p2 = subregions_p2_field[subregion_id, i, j] + sCMOS_noise_factor_p2_field[subregion_id, i, j]
                # Compute the cost function
                cost += (model_camera_p1-data_camera_p1*tm.log(model_camera_p1) + 
                        model_camera_p2 - data_camera_p2*tm.log(model_camera_p2))     # Poisson log-likelihood
                LLR += -2*(data_camera_p1-model_camera_p1+data_camera_p1*tm.log(model_camera_p1/data_camera_p1) +
                        data_camera_p2-model_camera_p2+data_camera_p2*tm.log(model_camera_p2/data_camera_p2))     # log-likelihood ratio between cost(model_camera) and cost(data_camera)
                # Compute the gradients
                dcdI_p1 += (model_camera_p1-data_camera_p1)/model_camera_p1*dmdI_p1 
                dcdI_p2 += (model_camera_p2-data_camera_p2)/model_camera_p2*dmdI_p2
                dcdbg_p1 += (model_camera_p1-data_camera_p1)/model_camera_p1*dmdbg_p1
                dcdbg_p2 += (model_camera_p2-data_camera_p2)/model_camera_p2*dmdbg_p2
                
                dcdx0 += (model_camera_p1-data_camera_p1)/model_camera_p1*dmdx0_p1 + (model_camera_p2-data_camera_p2)/model_camera_p2*dmdx0_p2
                dcdy0 += (model_camera_p1-data_camera_p1)/model_camera_p1*dmdy0_p1 + (model_camera_p2-data_camera_p2)/model_camera_p2*dmdy0_p2
                dcdz0 += (model_camera_p1-data_camera_p1)/model_camera_p1*dmdz0_p1 + (model_camera_p2-data_camera_p2)/model_camera_p2*dmdz0_p2
        
        # crossplane difference regularization
        dcdI_p1 += (intensity_p1_field[subregion_id] - intensity_p2_field[subregion_id]) * crossplane_difference_regularization
        dcdI_p2 += (intensity_p2_field[subregion_id] - intensity_p1_field[subregion_id]) * crossplane_difference_regularization
        dcdbg_p1 += (background_p1_field[subregion_id] - background_p2_field[subregion_id]) * crossplane_difference_regularization
        dcdbg_p2 += (background_p2_field[subregion_id] - background_p1_field[subregion_id]) * crossplane_difference_regularization
        
        return cost, LLR, dcdI_p1, dcdI_p2, dcdbg_p1, dcdbg_p2, dcdx0, dcdy0, dcdz0

    @ti.kernel
    def initialize_fields_ti(initialize_intensity_and_background: bool):
        for subregion_id in range(N_subregions):
            x0_field[subregion_id] = -0.5     
            y0_field[subregion_id] = -0.5
            # z0_field[subregion_id] = 0
            LLR_field[subregion_id] = 0
            cost_field[subregion_id] = 0

            if initialize_intensity_and_background:
                temp_total_photons_p1 = 0.0
                temp_total_photons_p2 = 0.0
                # Number of edge pixels in a square subregion:
                edge_pixels_p1 = ti.Vector([0.0 for _ in range(edge_count)])
                edge_pixels_p2 = ti.Vector([0.0 for _ in range(edge_count)])
                # id of the edge pixel
                idx = 0
                # Loop over all pixels in the subregion.
                for i in range(subregion_size):
                    for j in range(subregion_size):
                        val_p1 = subregions_p1_field[subregion_id, i, j] 
                        val_p2 = subregions_p2_field[subregion_id, i, j]
                        temp_total_photons_p1 += val_p1
                        temp_total_photons_p2 += val_p2
                        # If on the border, store the value.
                        if i == 0 or i == subregion_size - 1 or j == 0 or j == subregion_size - 1:
                            edge_pixels_p1[idx] = val_p1
                            edge_pixels_p2[idx] = val_p2
                            idx += 1

                # Sort the edge pixel values using bubble sort.
                # (For small arrays this is acceptable; for larger arrays consider a more efficient algorithm.)
                for i in range(edge_count):
                    for j in range(i + 1, edge_count):
                        if edge_pixels_p1[i] > edge_pixels_p1[j]:
                            tmp_p1 = edge_pixels_p1[i]
                            edge_pixels_p1[i] = edge_pixels_p1[j]
                            edge_pixels_p1[j] = tmp_p1
                        if edge_pixels_p2[i] > edge_pixels_p2[j]:
                            tmp_p2 = edge_pixels_p2[i]
                            edge_pixels_p2[i] = edge_pixels_p2[j]
                            edge_pixels_p2[j] = tmp_p2

                # The quarterly median is the middle element of the sorted edge pixels.
                quarterly_median = edge_pixels_p1[edge_count // 4]
                background_p1_field[subregion_id] = quarterly_median
                quarterly_median = edge_pixels_p2[edge_count // 4]
                background_p2_field[subregion_id] = quarterly_median

                # Estimate the intensity by subtracting the background contribution.
                intensity_val = temp_total_photons_p1 - quarterly_median * subregion_size * subregion_size
                intensity_p1_field[subregion_id] = tm.max(intensity_val, quarterly_median)
                intensity_val = temp_total_photons_p2 - quarterly_median * subregion_size * subregion_size
                intensity_p2_field[subregion_id] = tm.max(intensity_val, quarterly_median)

    @ti.kernel
    def gradient_descent_ti() -> ti.f32:  # type: ignore
        total_cost_change = 0.0
        # Loop over all subregions
        for subregion_id in range(N_subregions):
            # Store old values
            old_cost = cost_field[subregion_id]
            # Compute the cost and the gradients with respect to each parameter.
            cost, LLR, dcdI_p1, dcdI_p2, dcdbg_p1, dcdbg_p2, dcdx0, dcdy0, dcdz0 = cost_SMLM_ti(subregion_id)
            
            # Update biased first moment estimates for each parameter.
            m_variable[subregion_id][0] = beta_1 * m_variable[subregion_id][0] + (1 - beta_1) * dcdI_p1
            m_variable[subregion_id][1] = beta_1 * m_variable[subregion_id][1] + (1 - beta_1) * dcdbg_p1
            m_variable[subregion_id][2] = beta_1 * m_variable[subregion_id][2] + (1 - beta_1) * dcdI_p2
            m_variable[subregion_id][3] = beta_1 * m_variable[subregion_id][3] + (1 - beta_1) * dcdbg_p2
            m_variable[subregion_id][4] = beta_1 * m_variable[subregion_id][4] + (1 - beta_1) * dcdx0
            m_variable[subregion_id][5] = beta_1 * m_variable[subregion_id][5] + (1 - beta_1) * dcdy0
            m_variable[subregion_id][6] = beta_1 * m_variable[subregion_id][6] + (1 - beta_1) * dcdz0

            # Update biased second raw moment estimates for each parameter.
            v_variable[subregion_id][0] = beta_2 * v_variable[subregion_id][0] + (1 - beta_2) * dcdI_p1 * dcdI_p1
            v_variable[subregion_id][1] = beta_2 * v_variable[subregion_id][1] + (1 - beta_2) * dcdbg_p1 * dcdbg_p1
            v_variable[subregion_id][2] = beta_2 * v_variable[subregion_id][2] + (1 - beta_2) * dcdI_p2 * dcdI_p2
            v_variable[subregion_id][3] = beta_2 * v_variable[subregion_id][3] + (1 - beta_2) * dcdbg_p2 * dcdbg_p2
            v_variable[subregion_id][4] = beta_2 * v_variable[subregion_id][4] + (1 - beta_2) * dcdx0 * dcdx0
            v_variable[subregion_id][5] = beta_2 * v_variable[subregion_id][5] + (1 - beta_2) * dcdy0 * dcdy0
            v_variable[subregion_id][6] = beta_2 * v_variable[subregion_id][6] + (1 - beta_2) * dcdz0 * dcdz0

            # Bias correction using the current iteration number stored in n_field.
            # Here, n_field[None] returns the single iteration count stored in the global field.
            m_variable_hat = m_variable[subregion_id] / (1 - beta_1 ** (n_field[None] + 1))
            v_variable_hat = v_variable[subregion_id] / (1 - beta_2 ** (n_field[None] + 1))

            # Update the parameters using the Adam update rule.
            intensity_p1_field[subregion_id] -= learning_rates[0] * m_variable_hat[0] / (ti.sqrt(v_variable_hat[0]) + eps)
            background_p1_field[subregion_id] -= learning_rates[1] * m_variable_hat[1] / (ti.sqrt(v_variable_hat[1]) + eps)
            intensity_p2_field[subregion_id] -= learning_rates[2] * m_variable_hat[2] / (ti.sqrt(v_variable_hat[2]) + eps)
            background_p2_field[subregion_id] -= learning_rates[3] * m_variable_hat[3] / (ti.sqrt(v_variable_hat[3]) + eps)
            x0_field[subregion_id] -= learning_rates[4] * m_variable_hat[4] / (ti.sqrt(v_variable_hat[4]) + eps)
            y0_field[subregion_id] -= learning_rates[5] * m_variable_hat[5] / (ti.sqrt(v_variable_hat[5]) + eps)
            z0_field[subregion_id] -= learning_rates[6] * m_variable_hat[6] / (ti.sqrt(v_variable_hat[6]) + eps)
            # Compute the cost function
            cost_field[subregion_id] = cost
            LLR_field[subregion_id] = LLR    
            
            # Compute metrics
            total_cost_change += ti.abs(cost - old_cost)
        return total_cost_change / N_subregions

    def taichi_to_numpy():
        # convert the fields to numpy arrays
        I_p1_numpy = intensity_p1_field.to_numpy()
        I_p2_numpy = intensity_p2_field.to_numpy()
        bg_p1_numpy = background_p1_field.to_numpy()
        bg_p2_numpy = background_p2_field.to_numpy()
        x0_numpy = x0_field.to_numpy()
        y0_numpy = y0_field.to_numpy()
        z0_numpy = z0_field.to_numpy()
        LLR_numpy = LLR_field.to_numpy()

        sublocalizations = np.array([x0_numpy, y0_numpy, z0_numpy]).T
        localizations = np.array([x0_numpy, y0_numpy]).T + coordinates      # the x and y are swapped due to the image coordinate system difference
        localizations = np.array([localizations[:, 0], localizations[:, 1], z0_numpy]).T

        result = {'intensities_p1': I_p1_numpy,
                    'intensities_p2': I_p2_numpy,
                    'sublocalizations': sublocalizations,
                    'localizations': localizations,
                    'background_p1': bg_p1_numpy,
                    'background_p2': bg_p2_numpy,
                    'loglikelihood_ratio': LLR_numpy,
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