import numpy

try:
    import cupy as np
    import cupyx

    np.cuda.runtime.getDeviceCount()
    GPU = True
except Exception:
    np = numpy
    GPU = False

DTYPE = np.float32


def to_cpu(array):
    return array.get() if GPU else array


def scatter_add(target, indices, values):
    if GPU:
        cupyx.scatter_add(target, indices, values)
    else:
        numpy.add.at(target, indices, values)
