"""اختيار أرقام من قسم التدريب بتسلسل ثابت ودون تكرار."""

import numpy as np
from pathlib import Path

def samples(root, quick):
    # لا ندخل قسم الاختبار في أي خطوة من التجربة.
    with np.load(Path(root)/'mnist.npz') as archive:
        x, y = archive['x_train'], archive['y_train']
    assert x.shape == (60000,28,28) and y.shape == (60000,)
    # نأخذ أول 10000 فهرس بعد الخلط، أو 1000 للعرض. لا تؤثر هوية الرقم في الاختيار.
    ids = np.random.default_rng(42).permutation(len(x))[:1000 if quick else 10000]
    # نفرد الصورة إلى 784 قيمة بين صفر وواحد ونحفظ فهرسها الأصلي لتتبع الأخطاء.
    return x[ids].reshape(len(ids),784).astype('float32')/255, y[ids], ids
