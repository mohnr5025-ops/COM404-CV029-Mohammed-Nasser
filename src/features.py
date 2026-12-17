"""الانتقال من 784 بُعداً إلى 50 مركبة رئيسية."""

from sklearn.decomposition import PCA

def project(x):
    # يتعلم PCA اتجاهات التباين من الصور فقط. تثبيت البذرة يجعل الحل العشوائي قابلاً للتكرار.
    transform = PCA(n_components=50, random_state=42, svd_solver='randomized')
    # نحتفظ بالكائن المدرّب لإعادة المراكز إلى فضاء البكسلات وحساب التباين المحفوظ.
    return transform.fit_transform(x), transform
