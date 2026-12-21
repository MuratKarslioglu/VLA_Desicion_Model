"""vad_lib: iniş yeri seçimi (Visual Action Decision) öğrenme kütüphanesi.

Modüller
--------
terrain   : sentetik Ay arazisi üretir, tehlike (hazard) ve etiket hesaplar
diagrams  : not defterlerinde kullanılan akış diyagramı çizicileri
models    : küçük CNN ve torchvision omurgaları (ResNet18, MobileNetV3-Small)
train     : eğitim döngüsü, ölçütler, gecikme ölçümü
"""
GRID = 3            # görüntü GRID x GRID hücreye bölünür
N_CLASSES = GRID * GRID
IMG_SIZE = 96       # kare görüntü kenarı (piksel)
