"""التأكد من فرق النقاء عن دقة التعيين واحداً لواحد."""

from evaluate import table
import numpy as np
# Two clusters have the same majority. Purity can exceed one-to-one accuracy.
# هذه أرقام مصغرة لاختبار الحساب. عنقودان يتفقان على الرقم واحد.
labels=np.array([1,1,1,1,2,2])
ids=np.array([0,0,1,1,2,2])
counts,major,acc=table(labels,ids)
assert counts.max(1).sum()==6 and np.isclose(acc,4/6)
assert list(major[:3])==[1,1,2]
# تغيير أسماء العناقيد وحده يجب ألا يغير النتيجة المثلى.
assert np.isclose(table(labels,9-ids)[2],acc)
print('PASS: duplicate majorities and invariance to cluster numbering')
