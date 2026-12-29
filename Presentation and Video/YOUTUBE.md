# YouTube upload kit

Video: "Food calorie estimator: project video" (about 60 s, 1920×1080).
Export the MP4 from the video's page (the download arrow, Export).

## Title (pick one, under 70 characters)

1. Food Image Classification with Calorie Estimation | CNN Deep Learning Project
2. AI Calorie Counter: 127 Dishes incl. Nihari, Haleem & Karahi (PyTorch + Flutter)
3. Snap a Plate, Get Calories: EfficientNet vs CNN from Scratch | ANN & DL Project

## Description

```
Can a phone look at a plate of food and tell you what it is and roughly how many calories it has?
This is our course project for Artificial Neural Networks & Deep Learning.

What we built
• A CNN that recognises 127 dishes: the 101 Food-101 dishes, 20 South Asian dishes, plus nihari, haleem, karahi, chicken tikka, butter chicken and paratha
• About 113,000 training photos from Hugging Face, Kaggle and Openverse (Creative Commons, checked by hand)
• Calorie estimates per serving from a calorie table (typical averages, not lab measurements)
• A FastAPI website: upload a photo or use the camera
• A Flutter app for Android and iPhone that runs fully offline (ONNX Runtime, 16.7 MB model)

Results
• 20 dishes: pretrained EfficientNet-B0 92.5% top-1 vs our FoodCNN from scratch 48.5% (similar size: 4.0 M vs 4.9 M parameters)
• Final model, 127 dishes: 78.7% top-1, 94.1% top-5, mean calorie error about 30 kcal
• ONNX export matches PyTorch on 1,500 test photos (float16 halves the size with no loss; int8 collapses accuracy)

Chapters
0:00 Intro and dataset
0:11 Scratch CNN vs EfficientNet
0:24 Calories and the website
0:36 Offline mobile app

Tools: PyTorch, torchvision, Hugging Face Datasets, FastAPI, ONNX, ONNX Runtime, Flutter

Team: [Team member names]
Instructor: [Instructor]

Credits
• Food-101 (Bossard et al., 2014), via Hugging Face
• Indian food datasets on Hugging Face; Pakistani dishes dataset on Kaggle
• Openverse images under Creative Commons, credited in data/custom/ATTRIBUTION.csv
• Nihari photo shown in the app: "Nihari at Karim's" by sumeet.moghe, CC BY-NC-SA 2.0
• Music: original score made with the video

Calorie values are approximate averages for a typical serving.
```

## Tags

food image classification, calorie estimation, deep learning project, CNN, convolutional neural network, transfer learning, EfficientNet, PyTorch, computer vision, Food-101, Pakistani food, Indian food, nihari, biryani, ONNX, Flutter app, offline AI, FastAPI, ANN course project, machine learning project

## Before you upload

- Fill in `[Team member names]` and `[Instructor]` (also on the deck's cover slide).
- **Licence of the nihari photo.** The app screenshots in the video show the photo "Nihari at Karim's" (CC BY-NC-SA 2.0). NC means no commercial use: leave the video **unmonetized**. SA (share-alike) means a work built on it should carry the same licence, so the safest choice is to set the video to CC BY-NC-SA in the description, or retake those screenshots with a nihari photo of your own. (General guidance, not legal advice.)
- Biryani and jalebi photos from the training datasets have unclear licences. The video doesn't show them (those dishes are drawn), but avoid using them in a thumbnail.
- Thumbnail idea: a frame from the "127 dishes" scene or the phone showing "Nihari · 525 kcal".
- Narration: the script for each scene is saved in the video. Record it on the video's page with the microphone next to Play, then export.
