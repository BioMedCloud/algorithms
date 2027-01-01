import numpy as np
import taichi as ti
import taichi.math as tm
import itertools
from typing import List, Optional, Callable

def get_render_image_function(dimension, Sigma2):
    if dimension == 2:
        @ti.func
        def gaussian(x, y, Sigma2):
            return tm.exp(-(x ** 2 + y ** 2) / (2 * Sigma2)) / (2 * tm.pi * Sigma2)
    elif dimension == 3:
        @ti.func
        def gaussian(x, y, z, Sigma2):
            return tm.exp(-(x ** 2 + y ** 2 + z ** 2) / (2 * Sigma2)) / (2 * tm.pi * Sigma2) ** 1.5

    if dimension == 2:
        @ti.kernel
        def render_image(img_filtered_field: ti.template(), particles: ti.template(), drift: ti.types.vector(dimension, ti.f32), scale_factor: float):  # type: ignore
            kernel_size = int(Sigma2 * 2)
            image_size = img_filtered_field.shape
            for x, y in ti.ndrange(image_size[0], image_size[1]):
                img_filtered_field[x, y] = 0
            for k in particles:
                x, y = (particles[k] + drift) * scale_factor
                for dx in range(-kernel_size, kernel_size + 1):
                    for dy in range(-kernel_size, kernel_size + 1):
                        if 0 <= x + dx < image_size[0] and 0 <= y + dy < image_size[1]:
                            x_i = int(x + dx)
                            y_i = int(y + dy)
                            img_filtered_field[x_i, y_i] += gaussian(x_i - x, y_i - y, Sigma2)
    elif dimension == 3:
        @ti.kernel
        def render_image(img_filtered_field: ti.template(), particles: ti.template(), drift: ti.types.vector(dimension, ti.f32), scale_factor: float):  # type: ignore
            kernel_size = int(Sigma2 * 2)
            image_size = img_filtered_field.shape
            for x, y, z in ti.ndrange(image_size[0], image_size[1], image_size[2]):
                img_filtered_field[x, y, z] = 0
            for k in particles:
                x, y, z = (particles[k] + drift) * scale_factor
                for dx in range(-kernel_size, kernel_size + 1):
                    for dy in range(-kernel_size, kernel_size + 1):
                        for dz in range(-kernel_size, kernel_size + 1):
                            if 0 <= x + dx < image_size[0] and 0 <= y + dy < image_size[1] and 0 <= z + dz < image_size[2]:
                                x_i = int(x + dx)
                                y_i = int(y + dy)
                                z_i = int(z + dz)
                                img_filtered_field[x_i, y_i, z_i] += gaussian(x_i - x, y_i - y, z_i - z, Sigma2)

    return render_image

def drift_correcting(localizations,
                     image_size: List[int],
                     amplify_factor=1,  # 10 4 2 1
                     Sigma2=1,  # 1 1 1 1
                     gradian_descent_iterations=10,  # 10 10 10 10
                     gradian_descent_learning_rate=0.00004,  # 0.0005 0.0001 0.000025 0.00004
                     on_progress_updated: Optional[Callable]=None,
                     prescale=None):
    if not on_progress_updated is None:
        on_progress_updated(0)

    if not prescale is None:
        localizations = [e * prescale for e in localizations]

    # Drift is measured between blocks of frames, so a movie with a single block has nothing to compare.
    if len(localizations) == 1:
        if not on_progress_updated is None:
            on_progress_updated(1)
        unchanged = np.array(localizations[0])
        return np.zeros((1, len(image_size))), unchanged if prescale is None else unchanged / prescale

    dimension = len(image_size)
    assert dimension in [2, 3]  # 考虑在未来推广到一般维数
    image_size = [e * amplify_factor for e in image_size]
    num_images = len(localizations)
    indices = list(range(num_images))
    pairs = list(itertools.combinations(indices, 2))  # [(0, 1), (0, 2), ..., (num_images - 2, num_images - 1)]
    
    ti.init(arch=ti.gpu)
    # img_filtered_field = []
    img_filtered_field_0 = ti.field(dtype=ti.f32, shape=image_size)
    img_filtered_field_1 = ti.field(dtype=ti.f32, shape=image_size)
    loc_field = []
    # grad_image = ti.Vector.field(2, dtype=ti.f32, shape=image_size)

    for e in localizations:
        particles = np.array(e, dtype=np.float32)
        # img_filtered_field.append()
        loc_field.append(ti.Vector.field(dimension, dtype=ti.f32, shape=len(particles)))
        loc_field[-1].from_numpy(particles)

    render_image = get_render_image_function(dimension, Sigma2)

    @ti.kernel
    def image_limit(a: ti.template(), max_value: float):  # type: ignore
        for I in ti.grouped(a):
            a[I] = tm.min(a[I], max_value)

    @ti.kernel
    def image_dot(a: ti.template(), b: ti.template()) -> float:  # type: ignore
        result = 0.
        for I in ti.grouped(a):
            result += a[I] * b[I]
        return result

    def grad_dot(particles_1, particles_2, image_1, image_2, drift=None, amplify_factor=1, small_quantity=0.001, need_render_the_first_image=False):
        if drift is None:
            drift = [0] * dimension
        
        if need_render_the_first_image:
            render_image(image_1, particles_1, ti.Vector(np.zeros(dimension)), amplify_factor)
        # image_limit(image_1, 1000)
        
        render_image(image_2, particles_2, ti.Vector(drift), amplify_factor)
        a = image_dot(image_1, image_2)

        result = []
        for i in range(dimension):
            drift_with_small_change = np.array(drift, dtype=np.float32)
            drift_with_small_change[i] += small_quantity
            render_image(image_2, particles_2, ti.Vector(drift_with_small_change), amplify_factor)
            # image_limit(image_2, 1000)

            b = image_dot(image_1, image_2)
            result.append((b - a) / small_quantity)
        
        return np.array(result)

    def find_drift(particles_1, particles_2, initial_drift=None, amplify_factor=1, steps=10, learning_rate=0.0005):
        if initial_drift is None:
            initial_drift = [0] * dimension
        
        drift = np.array(initial_drift, dtype=np.float32)
        render_image(img_filtered_field_0, particles_1, ti.Vector(np.zeros(dimension)), amplify_factor)

        # Adam parameters
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8

        # Initialize moment estimates
        m = 0
        v = 0
        t = 0  # time step
        for i in range(steps):
            t += 1
            grad = grad_dot(particles_1, particles_2, img_filtered_field_0, img_filtered_field_1, drift=drift, amplify_factor=amplify_factor)

            if abs(grad).max() < 1e-6:
                break
            # drift += grad * learning_rate

            # Update biased first moment estimate
            m = beta1 * m + (1 - beta1) * grad

            # Update biased second raw moment estimate
            v = beta2 * v + (1 - beta2) * (grad ** 2)

            # Compute bias-corrected moment estimates
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)

            # Update drift using Adam formula
            drift += learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

        return drift

    def create_matrix_A(N):
        # Initialize the matrix with zeros
        A = np.zeros(((N*(N+1))//2, N))
        
        # Diagonal part
        for i in range(N):
            A[i, i] = 1

        # Off-diagonal part
        k = N
        for i in range(N):
            for j in range(i+1, N):
                A[k, i] = -1
                A[k, j] = 1
                k += 1
                
        return A

    if not on_progress_updated is None:
        on_progress_updated(1 / (len(pairs) + 2))
    
    pairwise_drifts = []
    for i, pair in enumerate(pairs):  # Main loop
        image_id_1, image_id_2 = pair
        if i == 0 or pair[0] != pairs[i - 1][0]:
            initial_drift = np.zeros(dimension)
        # else:
        elif i == 1 or pair[0] != pairs[i - 2][0]:
            initial_drift = -pairwise_drifts[-1]
        else:
            initial_drift = -(pairwise_drifts[-1] + (pairwise_drifts[-1] - pairwise_drifts[-2]))
        drift = find_drift(loc_field[image_id_1],
                           loc_field[image_id_2],
                           initial_drift=initial_drift,
                           amplify_factor=amplify_factor,
                           steps=gradian_descent_iterations,
                           learning_rate=gradian_descent_learning_rate)
        pairwise_drifts.append(-drift)
        print("drift =", -drift)

        if not on_progress_updated is None:
            on_progress_updated((i + 2) / (len(pairs) + 2))
    pairwise_drifts = np.array(pairwise_drifts)

    N = num_images - 1  # number of cumulative drifts
    A = create_matrix_A(N)    
    cumulate_drifts = np.zeros((num_images, dimension))
    # Solve for x
    for i in range(dimension):
        cumulate_drifts[1:(num_images), i] = np.linalg.lstsq(A, pairwise_drifts[:, i], rcond=None)[0]

    for i in range(num_images):
        print("final drift =", cumulate_drifts[i])

    ti.reset()

    if not on_progress_updated is None:
        on_progress_updated(1)

    localizations = np.concatenate([e1 - e2 for e1, e2 in zip(localizations, cumulate_drifts)])

    if not prescale is None:
        localizations /= prescale
        cumulate_drifts /= prescale

    return cumulate_drifts, localizations
