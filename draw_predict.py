import numpy as np
import pygame
import torch
from train_mnist import DigitNet

model = DigitNet()
model.load_state_dict(torch.load("mnist_model.pt", map_location="cpu", weights_only=True))
model.eval()

pygame.init()
CANVAS_SIZE = 280
PANEL_WIDTH = 300
WIDTH, HEIGHT = CANVAS_SIZE + PANEL_WIDTH, 360

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("MNIST Live Digit Recognizer")
font = pygame.font.SysFont("consolas", 18)
big_font = pygame.font.SysFont("consolas", 36, bold=True)
small_font = pygame.font.SysFont("consolas", 14)

canvas = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE))
canvas.fill((0, 0, 0))

clock = pygame.time.Clock()
drawing = False
last_pos = None
probs = np.zeros(10)
has_ink = False


def predict_canvas():
    small_surf = pygame.transform.smoothscale(canvas, (28, 28))
    arr = pygame.surfarray.array3d(small_surf)[:, :, 0].T.astype(np.float32) / 255.0

    if arr.max() < 0.05:
        return np.zeros(10), False

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze().numpy()
    return probabilities, True


running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if event.pos[0] < CANVAS_SIZE and event.pos[1] < CANVAS_SIZE:
                drawing = True
                last_pos = event.pos

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            drawing = False
            last_pos = None
            probs, has_ink = predict_canvas()

        elif event.type == pygame.MOUSEMOTION and drawing:
            curr_pos = event.pos
            if last_pos is not None:
                pygame.draw.line(canvas, (255, 255, 255), last_pos, curr_pos, 20)
            pygame.draw.circle(canvas, (255, 255, 255), curr_pos, 10)
            last_pos = curr_pos
            probs, has_ink = predict_canvas()

        elif event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_c, pygame.K_SPACE, pygame.K_BACKSPACE):
                canvas.fill((0, 0, 0))
                probs = np.zeros(10)
                has_ink = False

    screen.fill((18, 20, 24))
    screen.blit(canvas, (0, 0))
    pygame.draw.rect(screen, (60, 68, 80), (0, 0, CANVAS_SIZE, CANVAS_SIZE), 2)

    pred_digit = int(np.argmax(probs))
    conf = probs[pred_digit] * 100
    header_text = f"Pred: {pred_digit} ({conf:.1f}%)" if has_ink else "Draw 0-9"
    header_color = (0, 230, 130) if has_ink else (160, 170, 180)
    screen.blit(big_font.render(header_text, True, header_color), (CANVAS_SIZE + 20, 14))

    for d in range(10):
        y_pos = 65 + d * 25
        p = float(probs[d])
        bar_w = int(p * 180)
        bar_color = (0, 220, 120) if (has_ink and d == pred_digit) else (0, 150, 220)

        label = font.render(f"{d}:", True, (210, 215, 220))
        screen.blit(label, (CANVAS_SIZE + 20, y_pos))
        pygame.draw.rect(screen, (35, 40, 48), (CANVAS_SIZE + 50, y_pos + 3, 180, 14))
        if bar_w > 0:
            pygame.draw.rect(screen, bar_color, (CANVAS_SIZE + 50, y_pos + 3, bar_w, 14))

        pct = small_font.render(f"{p*100:4.0f}%", True, (150, 160, 170))
        screen.blit(pct, (CANVAS_SIZE + 238, y_pos + 2))

    hint = small_font.render("[Mouse Drag] Draw   |   [C / Space] Clear Canvas", True, (140, 150, 160))
    screen.blit(hint, (14, HEIGHT - 28))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()