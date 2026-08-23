# 🎮 AI Rock Paper Scissors

A real-time Rock Paper Scissors game controlled using hand gestures through the webcam.

The project uses computer vision and hand landmark detection to recognize the player's gesture and play against an AI opponent.

## ✨ Features

- ✋ Real-time hand gesture recognition
- 🧠 AI opponent with random move selection
- 🎮 Rock, Paper, Scissors gameplay
- 🏆 Best of 3 match system
- 🔄 Automatic rounds without restarting the game
- 📷 Real-time webcam interaction
- 🟢 Visual result feedback for wins
- 🔴 Visual result feedback for losses
- ⏱️ Countdown before each round
- 💻 Built with Python

## 🧠 Technologies

- Python 3.12
- OpenCV
- MediaPipe
- NumPy

## ✋ Gesture Recognition

The system recognizes three hand gestures:

| Gesture | Move |
|---|---|
| ✊ | Rock |
| ✋ | Paper |
| ✌️ | Scissors |

## 🎮 How to Play

1. Start the game.
2. Press `SPACE` to begin the match.
3. Show your hand gesture to the camera.
4. Wait for the countdown.
5. The AI selects its move automatically.
6. The winner of the round is displayed.
7. The next round starts automatically.
8. The first player to win two rounds wins the match.

Press `Q` to quit the game.

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/itshatun/rock-paper-scissors-cv.git
cd rock-paper-scissors-cv