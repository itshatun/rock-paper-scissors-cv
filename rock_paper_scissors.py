import cv2
import mediapipe as mp
import random
import time

# ==========================================
# MediaPipe Hand Landmarker
# ==========================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task",
        delegate=BaseOptions.Delegate.CPU
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)


# ==========================================
# Game settings
# ==========================================

choices = ["ROCK", "PAPER", "SCISSORS"]

player_score = 0
ai_score = 0

player_choice = "UNKNOWN"
ai_choice = "-"

result_text = ""

game_started = False
match_over = False

countdown = False
countdown_start = 0

showing_result = False
result_start = 0

ROUND_RESULT_TIME = 2.0


# ==========================================
# Gesture recognition
# ==========================================

def classify_gesture(hand):

    fingers = [
        (8, 6),
        (12, 10),
        (16, 14),
        (20, 18)
    ]

    extended = 0

    for tip, pip in fingers:

        if hand[tip].y < hand[pip].y:
            extended += 1

    if extended == 0:
        return "ROCK"

    elif extended == 2:
        return "SCISSORS"

    elif extended >= 4:
        return "PAPER"

    return "UNKNOWN"


# ==========================================
# Winner
# ==========================================

def get_winner(player, computer):

    if player == computer:
        return "DRAW"

    if (
        (player == "ROCK" and computer == "SCISSORS")
        or
        (player == "PAPER" and computer == "ROCK")
        or
        (player == "SCISSORS" and computer == "PAPER")
    ):
        return "YOU WIN!"

    return "AI WINS!"


# ==========================================
# Centered text
# ==========================================

def draw_centered_text(
    frame,
    text,
    y,
    font_scale,
    color=(255, 255, 255),
    thickness=2
):

    font = cv2.FONT_HERSHEY_SIMPLEX

    (text_width, text_height), _ = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness
    )

    x = (frame.shape[1] - text_width) // 2

    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )


# ==========================================
# Start a new round
# ==========================================

def start_round():

    global countdown
    global countdown_start
    global player_choice
    global ai_choice
    global result_text
    global showing_result

    player_choice = "UNKNOWN"
    ai_choice = "-"
    result_text = ""

    showing_result = False

    countdown = True
    countdown_start = time.time()


# ==========================================
# Camera
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera")
    exit()


# ==========================================
# Main loop
# ==========================================

while True:

    success, frame = cap.read()

    if not success:
        print("Could not read camera")
        break

    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]


    # ======================================
    # Hand detection
    # ======================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    detection_result = landmarker.detect(mp_image)


    if detection_result.hand_landmarks:

        hand = detection_result.hand_landmarks[0]

        detected = classify_gesture(hand)

        if detected != "UNKNOWN":
            player_choice = detected

        for landmark in hand:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )


    # ======================================
    # Header
    # ======================================

    draw_centered_text(
        frame,
        "ROCK  |  PAPER  |  SCISSORS",
        55,
        1.1,
        (255, 255, 255),
        2
    )

    cv2.line(
        frame,
        (80, 80),
        (width - 80, 80),
        (180, 180, 180),
        1
    )


    # ======================================
    # Start screen
    # ======================================

    if not game_started:

        draw_centered_text(
            frame,
            "READY?",
            220,
            2.0,
            (255, 255, 255),
            4
        )

        draw_centered_text(
            frame,
            "BEST OF 3",
            275,
            1.0,
            (255, 255, 255),
            2
        )

        draw_centered_text(
            frame,
            "First to 2 wins",
            320,
            0.8,
            (220, 220, 220),
            2
        )

        draw_centered_text(
            frame,
            "Press SPACE to start",
            390,
            0.8,
            (255, 255, 255),
            2
        )

        draw_centered_text(
            frame,
            "Q  |  QUIT",
            height - 40,
            0.6,
            (200, 200, 200),
            1
        )


    else:

        # ==================================
        # YOU
        # ==================================

        cv2.putText(
            frame,
            "YOU",
            (100, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            player_choice,
            (70, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 120),
            2,
            cv2.LINE_AA
        )


        # ==================================
        # AI
        # ==================================

        cv2.putText(
            frame,
            "AI",
            (width - 150, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        if countdown:
            ai_display = "???"
        else:
            ai_display = ai_choice

        cv2.putText(
            frame,
            ai_display,
            (width - 190, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )


        # ==================================
        # Score
        # ==================================

        score_text = (
            f"YOU   {player_score}   -   "
            f"{ai_score}   AI"
        )

        draw_centered_text(
            frame,
            score_text,
            height - 75,
            0.9,
            (255, 255, 255),
            2
        )


        # ==================================
        # Countdown
        # ==================================

        if countdown:

            elapsed = time.time() - countdown_start

            number = 3 - int(elapsed)

            if number > 0:

                draw_centered_text(
                    frame,
                    str(number),
                    310,
                    4.0,
                    (255, 255, 255),
                    8
                )

            else:

                draw_centered_text(
                    frame,
                    "SHOOT!",
                    310,
                    2.2,
                    (255, 255, 255),
                    5
                )

                # ==================================
                # Finish round
                # ==================================

                if elapsed >= 3.5:

                    countdown = False

                    if player_choice in choices:

                        ai_choice = random.choice(choices)

                        result_text = get_winner(
                            player_choice,
                            ai_choice
                        )

                        # Update score
                        if result_text == "YOU WIN!":

                            player_score += 1

                        elif result_text == "AI WINS!":

                            ai_score += 1

                        # Check Best of 3
                        if player_score >= 2:

                            result_text = "YOU WIN THE MATCH!"
                            match_over = True

                        elif ai_score >= 2:

                            result_text = "AI WINS THE MATCH!"
                            match_over = True

                        else:

                            # Show round result
                            showing_result = True
                            result_start = time.time()


        # ==================================
        # Show round result
        # ==================================

        if showing_result and not match_over:

            if result_text == "YOU WIN!":

                result_color = (0, 255, 100)

            elif result_text == "AI WINS!":

                result_color = (80, 80, 255)

            else:

                result_color = (0, 220, 255)

            draw_centered_text(
                frame,
                result_text,
                315,
                1.5,
                result_color,
                4
            )

            # Automatically start next round
            if time.time() - result_start >= ROUND_RESULT_TIME:

                showing_result = False

                start_round()


        # ==================================
        # Match over
        # ==================================

        if match_over:

            if player_score >= 2:

                result_color = (0, 255, 100)

            else:

                result_color = (80, 80, 255)

            draw_centered_text(
                frame,
                result_text,
                315,
                1.5,
                result_color,
                4
            )

            draw_centered_text(
                frame,
                "MATCH OVER",
                355,
                0.75,
                (255, 255, 255),
                2
            )

            draw_centered_text(
                frame,
                "SPACE  |  NEW MATCH",
                height - 30,
                0.55,
                (220, 220, 220),
                1
            )


        # ==================================
        # Controls
        # ==================================

        if not showing_result and not match_over:

            draw_centered_text(
                frame,
                "Q  |  QUIT",
                height - 30,
                0.55,
                (220, 220, 220),
                1
            )


    # ======================================
    # Show
    # ======================================

    cv2.imshow(
        "Rock Paper Scissors",
        frame
    )


    # ======================================
    # Keyboard
    # ======================================

    key = cv2.waitKey(1) & 0xFF


    # ======================================
    # Start match / New match
    # ======================================

    if key == ord(" ") and not countdown:

        # Start a completely new match
        if not game_started or match_over:

            player_score = 0
            ai_score = 0

            player_choice = "UNKNOWN"
            ai_choice = "-"

            result_text = ""

            match_over = False
            showing_result = False

            game_started = True

            start_round()


    elif key == ord("q"):

        break


# ==========================================
# Close
# ==========================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()