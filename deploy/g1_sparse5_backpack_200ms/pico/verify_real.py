import trt_local as t
import numpy as np
expected=t.data['action']
actual=np.stack([t.run(i).copy() for i in range(len(expected))])
print('recorded samples',len(expected),'max absolute error',abs(actual-expected).max())
assert np.isfinite(actual).all()
np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-4)
