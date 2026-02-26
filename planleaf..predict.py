import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing import image

# 1. நீங்கள் சேமித்த மாடலை லோட் (Load) செய்யவும்
# குறிப்பு: உங்கள் மாடல் பெயர் 'my_model.keras' அல்லது '.h5' என இருந்தால் அதை இங்கே மாற்றவும்
# 1. மாடலை லோட் செய்யவும் (சரியான பெயரை கொடுக்கவும்)
model = tf.keras.models.load_model('plantvillage_efficientnet_model.h5')


# 2. ஒரு புதிய இமேஜை டெஸ்ட் செய்ய தயார் செய்தல்
def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(224, 224)) # உங்கள் img_size 224x224
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Batch dimension சேர்த்தல்
    img_array /= 255.0 # Rescaling (பயிற்சியின் போது செய்தது போல)

    # 3. கணிப்பு (Prediction) செய்தல்
    prediction = model.predict(img_array)
    
    # கிளாஸ் பெயர்களைப் பெறுதல் (உங்கள் train_gen-ல் இருந்து)
        # 23-வது வரியில் உள்ள பிழையைச் சரிசெய்ய இதைச் சேர்க்கவும்:
    # உங்கள் மாடலில் உள்ள கிளாஸ்களின் பெயர்களை நீங்களே இங்கே கொடுக்க வேண்டும்
    class_names = ['Apple_Scab', 'Black_Rot', 'Cedar_Apple_Rust', 'Healthy'] # உதாரணத்திற்கு
    
    predicted_class = class_names[np.argmax(prediction)]
    print(f"Prediction: {predicted_class}")

    
    predicted_class = class_names[np.argmax(prediction)]

    confidence = np.max(prediction) * 100

    print(f"கண்டறியப்பட்ட நோய்: {predicted_class}")
    print(f"துல்லியம் (Confidence): {confidence:.2f}%")

# 4. சோதிக்க வேண்டிய இமேஜ் பாதையை இங்கே கொடுக்கவும்
predict_disease(r'C:\Users\Lenovo\Downloads\archive (1)\plantvillage dataset\test\leaf.jpg')
