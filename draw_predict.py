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
processed_preview = np.zeros((28, 28), dtype=np.float32)


def preprocess_mnist(surface):
    raw = pygame.surfarray.array3d(surface)[:, :, 0].T.astype(np.float32) / 255.0
    ys, xs = np.nonzero(raw > 0.05)
    if len(ys) == 0:
        return np.zeros((28, 28), dtype=np.float32), False

    crop = raw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    crop_uint8 = np.clip(crop * 255.0, 0, 255).astype(np.uint8)
    rgb_crop = np.stack([crop_uint8.T] * 3, axis=-1)
    crop_surf = pygame.surfarray.make_surface(rgb_crop)
    scaled_surf = pygame.transform.smoothscale(crop_surf, (new_w, new_h))
    scaled_arr = pygame.surfarray.array3d(scaled_surf)[:, :, 0].T.astype(np.float32) / 255.0

    grid = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    grid[top:top + new_h, left:left + new_w] = scaled_arr

    total_mass = grid.sum()
    if total_mass > 0:
        y_indices, x_indices = np.indices((28, 28))
        cy = (y_indices * grid).sum() / total_mass
        cx = (x_indices * grid).sum() / total_mass
        shift_y = int(round(14.0 - cy))
        shift_x = int(round(14.0 - cx))
        grid = np.roll(grid, shift=(shift_y, shift_x), axis=(0, 1))
        if shift_y > 0:
            grid[:shift_y, :] = 0.0
        elif shift_y < 0:
            grid[shift_y:, :] = 0.0
        if shift_x > 0:
            grid[:, :shift_x] = 0.0
        elif shift_x < 0:
            grid[:, shift_x:] = 0.0

    return grid, True


def predict_canvas():
    arr, ink_present = preprocess_mnist(canvas)
    if not ink_present:
        return np.zeros(10), False, arr

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze().numpy()
    return probabilities, True, arr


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
            probs, has_ink, processed_preview = predict_canvas()

        elif event.type == pygame.MOUSEMOTION and drawing:
            curr_pos = event.pos
            if last_pos is not None:
                pygame.draw.line(canvas, (255, 255, 255), last_pos, curr_pos, 20)
            pygame.draw.circle(canvas, (255, 255, 255), curr_pos, 10)
            last_pos = curr_pos
            probs, has_ink, processed_preview = predict_canvas()

        elif event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_c, pygame.K_SPACE, pygame.K_BACKSPACE):
                canvas.fill((0, 0, 0))
                probs = np.zeros(10)
                has_ink = False
                processed_preview = np.zeros((28, 28), dtype=np.float32)

    screen.fill((18, 20, 24))
    screen.blit(canvas, (0, 0))
    pygame.draw.rect(screen, (60, 68, 80), (0, 0, CANVAS_SIZE, CANVAS_SIZE), 2)

    if has_ink:
        prev_u8 = np.clip(processed_preview.T * 255, 0, 255).astype(np.uint8)
        prev_surf = pygame.surfarray.make_surface(np.stack([prev_u8] * 3, axis=-1))
        prev_surf = pygame.transform.scale(prev_surf, (56, 56))
        screen.blit(prev_surf, (CANVAS_SIZE - 64, 8))
        pygame.draw.rect(screen, (0, 200, 255), (CANVAS_SIZE - 64, 8, 56, 56), 1)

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