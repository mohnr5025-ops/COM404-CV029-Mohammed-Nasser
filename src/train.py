"""مقارنة التجميع قبل PCA وبعده دون تمرير أي تسميات إلى النماذج."""

from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from time import perf_counter
from features import project

def fit(x, k=10, repeats=20):
    # نجرّب بدايات مختلفة ونحتفظ بأقل مجموع لمربعات المسافات داخل العناقيد.
    return KMeans(n_clusters=k, init='k-means++', n_init=repeats, random_state=42).fit(x)

def study(x, quick):
    repeats = 2 if quick else 20
    # نقيس وقت التجميع الخام وحده ونضم زمن الإسقاط إلى وقت الطريقة الثانية.
    start = perf_counter()
    raw = fit(x, repeats=repeats)
    middle = perf_counter()
    z, pca = project(x)
    compact = fit(z, repeats=repeats)
    end = perf_counter()
    print('K-means complete. Computing elbow and t-SNE...', flush=True)
    # نحسب التشتت على التمثيل المختزل حصراً ونعيد استخدام نموذج التجربة الرئيسية عند عشرة عناقيد.
    curve = [(k, compact.inertia_ if k==10 else fit(z,k,2 if quick else 5).inertia_)
             for k in range(5,21)]
    # نستخدم t-SNE للعرض بعد التدريب. لا تدخل إحداثياته في حساب النقاء.
    coords = TSNE(perplexity=30, random_state=42, init='pca').fit_transform(z[:3000])
    # نرجع مراكز PCA إلى 784 قيمة باستخدام التحويل العكسي حتى نستطيع رسمها.
    return [('Raw',raw,raw.cluster_centers_,middle-start,1.0),
            ('PCA-50',compact,pca.inverse_transform(compact.cluster_centers_),
             end-middle,float(pca.explained_variance_ratio_.sum()))], curve, coords
