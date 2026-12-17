"""تنزيل نسخة MNIST المنشورة عبر Keras والتحقق من سلامتها."""

from pathlib import Path
from urllib.request import urlretrieve
from hashlib import sha256

target = Path(__file__).parent / 'raw/mnist.npz'
target.parent.mkdir(exist_ok=True)
# يمكن وضع الملف يدوياً في المسار نفسه إذا تعذر التنزيل.
if not target.exists():
    urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz', target)
# البصمة تكشف التنزيل الناقص أو الملف المختلف قبل بدء التدريب.
if sha256(target.read_bytes()).hexdigest() != '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1':
    raise ValueError("Check the file or download it again")
print(target)
