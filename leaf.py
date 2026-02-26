import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0

# 1. தரவுப்பாதை மற்றும் அளவுருக்கள் (Dataset Path & Parameters)
# உங்கள் கணினியில் உள்ள 'color' கோப்புறையின் பாதையை இங்கே மாற்றவும்
dataset_path = 'C:/Users/lenovo/Downloads/archive (1)/plantvillage dataset/color' 
img_size = (224, 224)
batch_size = 32

# 2. தரவு செயலாக்கம் மற்றும் பெருக்குதல் (Data Augmentation)
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2 # 20% தரவு சோதனைக்காக (Validation)
)

train_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# 3. மாடல் உருவாக்கம் (Building the Model using Transfer Learning)
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = True # அதிக துல்லியத்திற்காக அனைத்து அடுக்குகளையும் பயிற்றுவித்தல்

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3), # Overfitting-ஐத் தவிர்க்க
    layers.Dense(train_gen.num_classes, activation='softmax')
])

# 4. கம்பைல் செய்தல் (Compiling)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 5. பயிற்சி அளித்தல் (Training)
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20, # அதிக துல்லியத்திற்கு 20-50 epochs வரை தேவைப்படலாம்
    verbose=1
)

# 6. மாடலைச் சேமித்தல் (Save Model)
model.save('plantvillage_efficientnet_model.h5')
print("மாடல் வெற்றிகரமாகச் சேமிக்கப்பட்டது!")
