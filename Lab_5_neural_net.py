"""
Лабораторная работа №5.
Реализация многослойного персептрона с алгоритмом обратного распространения
ошибки (Backpropagation) для распознавания образов (8 направлений стрелки).

Реализовано на чистом Python без использования сторонних библиотек ИНС.
"""

import json
import math
import os
import random
import threading
import tkinter as tk
from tkinter import messagebox, ttk

# Размер сетки изображения (20x20 = 400 входных нейронов)
GRID_SIZE = 20
INPUT_SIZE = GRID_SIZE * GRID_SIZE
HIDDEN_SIZE = 32

# Названия классов (Вариант 3: 8 направлений сторон света)
CLASSES = [
    "С (↑)",
    "СВ (↗)",
    "В (→)",
    "ЮВ (↘)",
    "Ю (↓)",
    "ЮЗ (↙)",
    "З (←)",
    "СЗ (↖)",
]

CLASS_FULL_NAMES = {
    "С (↑)": "Север",
    "СВ (↗)": "Северо-восток",
    "В (→)": "Восток",
    "ЮВ (↘)": "Юго-восток",
    "Ю (↓)": "Юг",
    "ЮЗ (↙)": "Юго-запад",
    "З (←)": "Запад",
    "СЗ (↖)": "Северо-запад",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_FILE = os.path.join(BASE_DIR, "dataset.json")
WEIGHTS_FILE = os.path.join(BASE_DIR, "weights.json")


# ============================================================================
# 1. РЕАЛИЗАЦИЯ НЕЙРОННОЙ СЕТИ (ООП-МОДЕЛЬ: НЕЙРОН, СИНАПС, СЛОЙ, СЕТЬ)
# ============================================================================


def sigmoid(x: float) -> float:
    """Сигмоидальная функция активации f(x) = 1 / (1 + e^(-x))."""
    if x < -500.0:
        return 0.0
    if x > 500.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


class Synapse:
    """Класс синапса — направленной связи с весом между двумя нейронами."""

    __slots__ = ("src", "dst", "weight")

    def __init__(self, src: "Neuron", dst: "Neuron", weight: float) -> None:
        self.src = src
        self.dst = dst
        self.weight = weight


class Neuron:
    """Класс искусственного нейрона со смещением (bias) и функцией активации."""

    __slots__ = ("bias", "output", "delta", "incoming", "outgoing")

    def __init__(self, bias: float = 0.0) -> None:
        self.bias = bias
        self.output = 0.0
        self.delta = 0.0
        self.incoming: list[Synapse] = []
        self.outgoing: list[Synapse] = []

    def activate(self) -> float:
        """Вычисляет взвешенную сумму входов + смещение и применяет сигмоиду."""
        total = self.bias
        for syn in self.incoming:
            total += syn.weight * syn.src.output
        self.output = sigmoid(total)
        return self.output


class Layer:
    """Класс слоя нейронной сети."""

    def __init__(self, size: int, is_input: bool = False) -> None:
        self.is_input = is_input
        self.neurons = [
            Neuron(bias=0.0 if is_input else random.uniform(-0.2, 0.2))
            for _ in range(size)
        ]

    def connect_to(self, next_layer: "Layer") -> None:
        """Создаёт полносвязные синапсы (от каждого нейрона к каждому)."""
        for src in self.neurons:
            for dst in next_layer.neurons:
                weight = random.uniform(-0.25, 0.25)
                synapse = Synapse(src, dst, weight)
                src.outgoing.append(synapse)
                dst.incoming.append(synapse)

    def forward(self) -> None:
        """Прямое распространение сигнала через все нейроны слоя."""
        if self.is_input:
            return
        for neuron in self.neurons:
            neuron.activate()


class NeuralNetwork:
    """Многослойный персептрон с обучением методом обратного распространения ошибки."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.input_layer = Layer(input_size, is_input=True)
        self.hidden_layer = Layer(hidden_size, is_input=False)
        self.output_layer = Layer(output_size, is_input=False)

        self.input_layer.connect_to(self.hidden_layer)
        self.hidden_layer.connect_to(self.output_layer)

    def reset_weights(self) -> None:
        """Повторно инициализирует веса и смещения малыми случайными числами."""
        for layer in (self.hidden_layer, self.output_layer):
            for neuron in layer.neurons:
                neuron.bias = random.uniform(-0.2, 0.2)
                for syn in neuron.incoming:
                    syn.weight = random.uniform(-0.25, 0.25)

    def predict(self, inputs: list[float]) -> list[float]:
        """Выполняет прямой проход сигнала и возвращает выходы сети."""
        for i, val in enumerate(inputs):
            self.input_layer.neurons[i].output = val

        self.hidden_layer.forward()
        self.output_layer.forward()

        return [n.output for n in self.output_layer.neurons]

    def train_sample(
        self, inputs: list[float], targets: list[float], lr: float
    ) -> float:
        """
        Обучает сеть на одном примере (алгоритм обратного распространения ошибки).
        Возвращает среднеквадратичную ошибку (MSE) на данном примере.
        """
        # 1. Прямое распространение
        outputs = self.predict(inputs)

        # 2. Вычисление ошибки выходного слоя
        sample_mse = 0.0
        for k, neuron in enumerate(self.output_layer.neurons):
            err = targets[k] - outputs[k]
            sample_mse += err * err
            neuron.delta = err * outputs[k] * (1.0 - outputs[k])

        # 3. Распространение ошибки назад к скрытому слою
        for neuron in self.hidden_layer.neurons:
            err_sum = 0.0
            for syn in neuron.outgoing:
                err_sum += syn.dst.delta * syn.weight
            out = neuron.output
            neuron.delta = err_sum * out * (1.0 - out)

        # 4. Обновление весов синапсов и смещений
        for layer in (self.hidden_layer, self.output_layer):
            for neuron in layer.neurons:
                lr_delta = lr * neuron.delta
                neuron.bias += lr_delta
                for syn in neuron.incoming:
                    syn.weight += lr_delta * syn.src.output

        return sample_mse / self.output_size

    def export_weights(self) -> dict:
        """Сериализует веса и смещения сети в словарь для сохранения в JSON."""
        return {
            "architecture": [self.input_size, self.hidden_size, self.output_size],
            "hidden_biases": [n.bias for n in self.hidden_layer.neurons],
            "hidden_weights": [
                [syn.weight for syn in n.incoming] for n in self.hidden_layer.neurons
            ],
            "output_biases": [n.bias for n in self.output_layer.neurons],
            "output_weights": [
                [syn.weight for syn in n.incoming] for n in self.output_layer.neurons
            ],
        }

    def import_weights(self, data: dict) -> bool:
        """Загружает веса и смещения из словаря. Возвращает True при успехе."""
        arch = data.get("architecture")
        if arch != [self.input_size, self.hidden_size, self.output_size]:
            return False

        for i, neuron in enumerate(self.hidden_layer.neurons):
            neuron.bias = data["hidden_biases"][i]
            for j, syn in enumerate(neuron.incoming):
                syn.weight = data["hidden_weights"][i][j]

        for i, neuron in enumerate(self.output_layer.neurons):
            neuron.bias = data["output_biases"][i]
            for j, syn in enumerate(neuron.incoming):
                syn.weight = data["output_weights"][i][j]

        return True


# ============================================================================
# 2. ГЕНЕРАТОР СТАРТОВОЙ ОБУЧАЮЩЕЙ ВЫБОРКИ
# ============================================================================


def _draw_segment(
    grid: list[int], r0: float, c0: float, r1: float, c1: float, thick: bool = False
) -> None:
    """Растеризует отрезок на матрице GRID_SIZE x GRID_SIZE."""
    steps = max(int(max(abs(r1 - r0), abs(c1 - c0)) * 3), 1)
    for s in range(steps + 1):
        t = s / steps
        r = int(round(r0 + (r1 - r0) * t))
        c = int(round(c0 + (c1 - c0) * t))
        offsets = [(0, 0), (0, 1), (1, 0)] if thick else [(0, 0)]
        for dr, dc in offsets:
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                grid[nr * GRID_SIZE + nc] = 1


def _make_arrow_bitmap(
    angle_deg: float, length: float = 6.5, wing_len: float = 5.0, thick: bool = False
) -> list[int]:
    """
    Создаёт растровый образ стрелки, направленной под углом angle_deg.
    0° — Север (вверх), далее по часовой стрелке: 45° — СВ, 90° — В и т.д.
    """
    grid = [0] * INPUT_SIZE
    center = (GRID_SIZE - 1) / 2.0

    # Перевод азимута (0° вверх, по часовой) в экранные координаты (r вниз, c вправо)
    rad = math.radians(angle_deg)
    dr = -math.cos(rad)
    dc = math.sin(rad)

    r_tail = center - dr * length
    c_tail = center - dc * length
    r_head = center + dr * length
    c_head = center + dc * length

    _draw_segment(grid, r_tail, c_tail, r_head, c_head, thick=thick)

    # Два крыла наконечника стрелки под углом ±140° от направления стрелки
    for wing_offset in (140.0, -140.0):
        w_rad = math.radians(angle_deg + wing_offset)
        w_dr = -math.cos(w_rad)
        w_dc = math.sin(w_rad)
        _draw_segment(
            grid,
            r_head,
            c_head,
            r_head + w_dr * wing_len,
            c_head + w_dc * wing_len,
            thick=thick,
        )

    return grid


def generate_default_dataset() -> list[dict]:
    """Генерирует базовую обучающую выборку из 24 примеров (по 3 на каждое направление)."""
    samples = []
    variants = [
        {"length": 6.5, "wing_len": 5.0, "thick": False},
        {"length": 6.5, "wing_len": 5.5, "thick": True},
        {"length": 5.2, "wing_len": 4.2, "thick": False},
    ]
    for idx, label in enumerate(CLASSES):
        angle = idx * 45.0
        for var in variants:
            samples.append(
                {
                    "label": label,
                    "pixels": _make_arrow_bitmap(
                        angle,
                        length=var["length"],
                        wing_len=var["wing_len"],
                        thick=var["thick"],
                    ),
                }
            )
    return samples


# ============================================================================
# 3. ГРАФИЧЕСКИЙ ИНТЕРФЕЙС ПРИЛОЖЕНИЯ (TKINTER)
# ============================================================================


class PatternRecognitionApp:
    """Графический интерфейс для рисования, управления выборкой и обучения ИНС."""

    CELL_PX = 19  # Размер одной клетки холста в пикселях

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Лабораторная работа №5 — Нейросеть: 8 направлений стрелки")
        self.root.resizable(False, False)

        # Состояние холста (400 пикселей: 0 — белый, 1 — чёрный)
        self.pixels: list[int] = [0] * INPUT_SIZE
        self.dataset: list[dict] = []
        self.loss_history: list[float] = []
        self.is_training = False

        # Инициализация нейронной сети
        self.nn = NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE, len(CLASSES))

        self._build_ui()
        self._load_initial_state()

    def _build_ui(self) -> None:
        """Создаёт вкладки и элементы интерфейса."""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        # Вкладка 1: Распознавание и управление выборкой
        self.tab_main = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_main, text="Распознавание и выборка")

        # Вкладка 2: Визуализация архитектуры сети и графика обучения
        self.tab_arch = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_arch, text="Архитектура ИНС и обучение")

        self._build_main_tab()
        self._build_architecture_tab()

    def _build_main_tab(self) -> None:
        """Строит основную вкладку (холст, результаты, CRUD выборки, обучение)."""
        # --- Левая колонка: Холст рисования ---
        left_frame = ttk.LabelFrame(
            self.tab_main, text="Поле ввода образа (20×20)", padding=8
        )
        left_frame.grid(row=0, column=0, sticky="ns", padx=(0, 8))

        canvas_dim = GRID_SIZE * self.CELL_PX
        self.canvas = tk.Canvas(
            left_frame,
            width=canvas_dim,
            height=canvas_dim,
            bg="white",
            highlightthickness=1,
            highlightbackground="#888888",
        )
        self.canvas.pack()

        # Привязка событий мыши (ЛКМ — рисовать, ПКМ — стирать)
        self.canvas.bind("<Button-1>", lambda e: self._paint(e, 1))
        self.canvas.bind("<B1-Motion>", lambda e: self._paint(e, 1))
        self.canvas.bind("<Button-3>", lambda e: self._paint(e, 0))
        self.canvas.bind("<B3-Motion>", lambda e: self._paint(e, 0))

        ttk.Label(
            left_frame,
            text="ЛКМ — рисовать пиксель, ПКМ — стирать",
            foreground="#555555",
        ).pack(pady=(6, 4))

        btn_canvas_row = ttk.Frame(left_frame)
        btn_canvas_row.pack(fill="x", pady=4)
        self.btn_predict = ttk.Button(
            btn_canvas_row, text="Распознать", command=self.process_predict
        )
        self.btn_predict.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.btn_clear = ttk.Button(
            btn_canvas_row, text="Очистить", command=self.clear_canvas
        )
        self.btn_clear.pack(side="left", expand=True, fill="x", padx=(4, 0))

        self._draw_grid()

        # --- Средняя колонка: Результат распознавания ---
        mid_frame = ttk.LabelFrame(
            self.tab_main, text="Результат распознавания", padding=8
        )
        mid_frame.grid(row=0, column=1, sticky="ns", padx=(0, 8))

        self.lbl_result = ttk.Label(
            mid_frame,
            text="—",
            font=("Segoe UI", 16, "bold"),
            foreground="#0052cc",
            anchor="center",
            width=18,
        )
        self.lbl_result.pack(pady=(4, 2))

        self.lbl_confidence = ttk.Label(
            mid_frame,
            text="Нарисуйте стрелку",
            font=("Segoe UI", 10),
            anchor="center",
        )
        self.lbl_confidence.pack(pady=(0, 10))

        ttk.Separator(mid_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(mid_frame, text="Активация выходных нейронов:").pack(
            anchor="w", pady=(2, 6)
        )

        # Шкалы уверенности для всех 8 классов
        self.prob_bars: dict[str, tuple[ttk.Progressbar, ttk.Label]] = {}
        for cls in CLASSES:
            row = ttk.Frame(mid_frame)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=cls, width=8).pack(side="left")
            bar = ttk.Progressbar(row, maximum=100, length=100)
            bar.pack(side="left", padx=4)
            pct = ttk.Label(row, text="0.0%", width=6, anchor="e")
            pct.pack(side="left")
            self.prob_bars[cls] = (bar, pct)

        # --- Правая колонка: Обучающая выборка (CRUD) и обучение ---
        right_frame = ttk.LabelFrame(
            self.tab_main, text="Обучающая выборка и обучение", padding=8
        )
        right_frame.grid(row=0, column=2, sticky="ns")

        # Выбор метки класса
        cls_row = ttk.Frame(right_frame)
        cls_row.pack(fill="x", pady=(0, 6))
        ttk.Label(cls_row, text="Класс:").pack(side="left")
        self.selected_class = tk.StringVar(value=CLASSES[0])
        self.cmb_class = ttk.Combobox(
            cls_row,
            textvariable=self.selected_class,
            values=CLASSES,
            state="readonly",
            width=14,
        )
        self.cmb_class.pack(side="right", fill="x", expand=True, padx=(6, 0))

        # Список элементов выборки
        list_frame = ttk.Frame(right_frame)
        list_frame.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical")
        self.lst_samples = tk.Listbox(
            list_frame,
            height=10,
            width=28,
            yscrollcommand=scrollbar.set,
            exportselection=False,
        )
        scrollbar.config(command=self.lst_samples.yview)
        self.lst_samples.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.lst_samples.bind("<<ListboxSelect>>", self.on_sample_select)

        # Кнопки CRUD (Добавление, Изменение, Удаление, Сброс)
        crud_frame = ttk.Frame(right_frame)
        crud_frame.pack(fill="x", pady=6)

        self.btn_add = ttk.Button(
            crud_frame, text="Добавить образ", command=self.add_sample
        )
        self.btn_add.grid(row=0, column=0, sticky="ew", padx=(0, 3), pady=2)

        self.btn_edit = ttk.Button(
            crud_frame, text="Изменить выбранный", command=self.update_sample
        )
        self.btn_edit.grid(row=0, column=1, sticky="ew", padx=(3, 0), pady=2)

        self.btn_del = ttk.Button(
            crud_frame, text="Удалить выбранный", command=self.delete_sample
        )
        self.btn_del.grid(row=1, column=0, sticky="ew", padx=(0, 3), pady=2)

        self.btn_reset = ttk.Button(
            crud_frame, text="Сброс к стартовой", command=self.reset_dataset
        )
        self.btn_reset.grid(row=1, column=1, sticky="ew", padx=(3, 0), pady=2)
        crud_frame.columnconfigure(0, weight=1)
        crud_frame.columnconfigure(1, weight=1)

        ttk.Separator(right_frame, orient="horizontal").pack(fill="x", pady=6)

        # Параметры и кнопка запуска обучения
        params_row = ttk.Frame(right_frame)
        params_row.pack(fill="x", pady=2)
        ttk.Label(params_row, text="Скорость (lr):").pack(side="left")
        self.var_lr = tk.StringVar(value="0.35")
        ttk.Entry(params_row, textvariable=self.var_lr, width=6).pack(
            side="left", padx=(4, 10)
        )
        ttk.Label(params_row, text="Эпохи:").pack(side="left")
        self.var_epochs = tk.StringVar(value="120")
        ttk.Entry(params_row, textvariable=self.var_epochs, width=6).pack(
            side="left", padx=(4, 0)
        )

        self.btn_train = ttk.Button(
            right_frame, text="Обучить нейросеть", command=self.start_training
        )
        self.btn_train.pack(fill="x", pady=(6, 4))

        self.train_progress = ttk.Progressbar(right_frame, maximum=100)
        self.train_progress.pack(fill="x", pady=2)

        self.lbl_status = ttk.Label(
            right_frame, text="Готово к работе", foreground="#333333", wraplength=220
        )
        self.lbl_status.pack(anchor="w", pady=(2, 0))

    def _build_architecture_tab(self) -> None:
        """Строит вкладку с визуальным представлением архитектуры ИНС и графиком MSE."""
        # Визуальная схема архитектуры
        arch_frame = ttk.LabelFrame(
            self.tab_arch,
            text="Визуальное представление архитектуры многослойного персептрона",
            padding=8,
        )
        arch_frame.pack(fill="x", pady=(0, 8))

        self.arch_canvas = tk.Canvas(
            arch_frame, width=820, height=230, bg="white", highlightthickness=1
        )
        self.arch_canvas.pack()
        self._draw_architecture_diagram()

        # График глобальной ошибки обучения
        loss_frame = ttk.LabelFrame(
            self.tab_arch, text="График глобальной ошибки (MSE) по эпохам", padding=8
        )
        loss_frame.pack(fill="both", expand=True)

        self.loss_canvas = tk.Canvas(
            loss_frame, width=820, height=190, bg="white", highlightthickness=1
        )
        self.loss_canvas.pack()
        self._draw_loss_plot()

    # ------------------------------------------------------------------------
    # Работа с холстом рисования
    # ------------------------------------------------------------------------

    def _draw_grid(self) -> None:
        """Полностью перерисовывает сетку 20x20 в соответствии с массивом pixels."""
        self.canvas.delete("all")
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                x0 = c * self.CELL_PX
                y0 = r * self.CELL_PX
                x1 = x0 + self.CELL_PX
                y1 = y0 + self.CELL_PX
                color = "#111111" if self.pixels[r * GRID_SIZE + c] else "#ffffff"
                self.canvas.create_rectangle(
                    x0,
                    y0,
                    x1,
                    y1,
                    fill=color,
                    outline="#e0e0e0",
                    tags=f"cell_{r}_{c}",
                )

    def _paint(self, event: tk.Event, value: int) -> None:
        """Обрабатывает рисование или стирание пикселя мышью."""
        c = event.x // self.CELL_PX
        r = event.y // self.CELL_PX
        if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
            idx = r * GRID_SIZE + c
            if self.pixels[idx] != value:
                self.pixels[idx] = value
                color = "#111111" if value else "#ffffff"
                self.canvas.itemconfig(f"cell_{r}_{c}", fill=color)

    def clear_canvas(self) -> None:
        """Очищает холст и сбрасывает отображаемый результат."""
        self.pixels = [0] * INPUT_SIZE
        self._draw_grid()
        self.lbl_result.config(text="—")
        self.lbl_confidence.config(text="Холст очищен")
        for cls in CLASSES:
            bar, pct = self.prob_bars[cls]
            bar["value"] = 0
            pct.config(text="0.0%")

    # ------------------------------------------------------------------------
    # Работа с обучающей выборкой (CRUD) и сохранением состояния
    # ------------------------------------------------------------------------

    def _load_initial_state(self) -> None:
        """Загружает выборку и веса из JSON или создаёт стартовую выборку и обучает сеть."""
        if os.path.exists(DATASET_FILE):
            try:
                with open(DATASET_FILE, "r", encoding="utf-8") as f:
                    self.dataset = json.load(f)
            except (OSError, json.JSONDecodeError):
                self.dataset = generate_default_dataset()
        else:
            self.dataset = generate_default_dataset()
            self._save_dataset()

        self._refresh_sample_list()

        loaded = False
        if os.path.exists(WEIGHTS_FILE):
            try:
                with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                    loaded = self.nn.import_weights(json.load(f))
            except (OSError, json.JSONDecodeError):
                loaded = False

        if loaded:
            self.lbl_status.config(
                text=f"Веса загружены. Образов в выборке: {len(self.dataset)}"
            )
        else:
            self.lbl_status.config(
                text="Запуск первичного обучения на стартовой выборке..."
            )
            self.root.after(150, self.start_training)

    def _save_dataset(self) -> None:
        """Сохраняет текущую обучающую выборку в файл dataset.json."""
        with open(DATASET_FILE, "w", encoding="utf-8") as f:
            json.dump(self.dataset, f, ensure_ascii=False)

    def _save_weights(self) -> None:
        """Сохраняет обученные веса в файл weights.json."""
        with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
            json.dump(self.nn.export_weights(), f)

    def _refresh_sample_list(self) -> None:
        """Обновляет список элементов обучающей выборки в Listbox."""
        self.lst_samples.delete(0, tk.END)
        for i, sample in enumerate(self.dataset, start=1):
            label = sample["label"]
            name = CLASS_FULL_NAMES.get(label, "")
            self.lst_samples.insert(tk.END, f"{i:02d}. {label} — {name}")

    def on_sample_select(self, _event: tk.Event) -> None:
        """Отображает выбранный из обучающей выборки образ на холсте."""
        sel = self.lst_samples.curselection()
        if not sel:
            return
        idx = sel[0]
        sample = self.dataset[idx]
        self.pixels = list(sample["pixels"])
        self.selected_class.set(sample["label"])
        self._draw_grid()

    def add_sample(self) -> None:
        """Добавляет текущий образ с холста в обучающую выборку."""
        if sum(self.pixels) == 0:
            messagebox.showwarning("Пустой образ", "Нарисуйте стрелку перед добавлением.")
            return
        self.dataset.append(
            {"label": self.selected_class.get(), "pixels": list(self.pixels)}
        )
        self._save_dataset()
        self._refresh_sample_list()
        self.lst_samples.selection_clear(0, tk.END)
        self.lst_samples.selection_set(tk.END)
        self.lbl_status.config(
            text=f"Образ добавлен. Всего в выборке: {len(self.dataset)}"
        )

    def update_sample(self) -> None:
        """Изменяет выбранный элемент обучающей выборки текущим рисунком и классом."""
        sel = self.lst_samples.curselection()
        if not sel:
            messagebox.showinfo(
                "Не выбран элемент", "Выберите элемент выборки в списке для изменения."
            )
            return
        if sum(self.pixels) == 0:
            messagebox.showwarning("Пустой образ", "Образ не может быть пустым.")
            return

        idx = sel[0]
        self.dataset[idx] = {
            "label": self.selected_class.get(),
            "pixels": list(self.pixels),
        }
        self._save_dataset()
        self._refresh_sample_list()
        self.lst_samples.selection_set(idx)
        self.lbl_status.config(text=f"Образ №{idx + 1} обновлён.")

    def delete_sample(self) -> None:
        """Удаляет выбранный элемент из обучающей выборки."""
        sel = self.lst_samples.curselection()
        if not sel:
            messagebox.showinfo(
                "Не выбран элемент", "Выберите элемент выборки в списке для удаления."
            )
            return
        idx = sel[0]
        del self.dataset[idx]
        self._save_dataset()
        self._refresh_sample_list()
        self.lbl_status.config(
            text=f"Образ удалён. Осталось в выборке: {len(self.dataset)}"
        )

    def reset_dataset(self) -> None:
        """Сбрасывает обучающую выборку к исходному набору из 24 примеров."""
        if messagebox.askyesno(
            "Сброс выборки",
            "Восстановить стартовую выборку (24 образа) и переобучить сеть?",
        ):
            self.dataset = generate_default_dataset()
            self._save_dataset()
            self._refresh_sample_list()
            self.start_training()

    # ------------------------------------------------------------------------
    # Обучение и распознавание
    # ------------------------------------------------------------------------

    def process_predict(self) -> None:
        """Передаёт рисунок в нейросеть и выводит наиболее вероятный класс."""
        if sum(self.pixels) == 0:
            messagebox.showinfo("Пустой холст", "Нарисуйте стрелку на поле слева.")
            return

        outputs = self.nn.predict([float(p) for p in self.pixels])
        total_act = sum(outputs) or 1.0
        probs = [out / total_act * 100.0 for out in outputs]

        best_idx = max(range(len(CLASSES)), key=lambda i: outputs[i])
        best_cls = CLASSES[best_idx]
        full_name = CLASS_FULL_NAMES.get(best_cls, "")

        self.lbl_result.config(text=best_cls)
        self.lbl_confidence.config(
            text=f"{full_name} ({probs[best_idx]:.1f}%)"
        )

        for i, cls in enumerate(CLASSES):
            bar, pct = self.prob_bars[cls]
            bar["value"] = probs[i]
            pct.config(text=f"{probs[i]:.1f}%")

    def _set_controls_state(self, enabled: bool) -> None:
        """Блокирует/разблокирует кнопки управления на время обучения."""
        state = "normal" if enabled else "disabled"
        for btn in (
            self.btn_predict,
            self.btn_clear,
            self.btn_add,
            self.btn_edit,
            self.btn_del,
            self.btn_reset,
            self.btn_train,
        ):
            btn.config(state=state)

    def start_training(self) -> None:
        """Запускает обучение персептрона в отдельном потоке."""
        if self.is_training:
            return
        if not self.dataset:
            messagebox.showwarning(
                "Пустая выборка", "Добавьте хотя бы один образ в обучающую выборку."
            )
            return

        try:
            lr = float(self.var_lr.get().replace(",", "."))
            max_epochs = int(self.var_epochs.get())
            if lr <= 0 or max_epochs <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Ошибка параметров", "Скорость обучения и число эпох должны быть > 0."
            )
            return

        # Подготовка копии выборки с целевыми векторами (0.99 для нужного класса, 0.01 для остальных)
        prepared_data = []
        for sample in self.dataset:
            cls_idx = CLASSES.index(sample["label"])
            target = [0.01] * len(CLASSES)
            target[cls_idx] = 0.99
            inputs = [float(p) for p in sample["pixels"]]
            prepared_data.append((inputs, target))

        self.is_training = True
        self.loss_history = []
        self._set_controls_state(False)
        self.train_progress["value"] = 0
        self.lbl_status.config(text="Идёт обучение сети...")

        thread = threading.Thread(
            target=self._training_worker,
            args=(prepared_data, lr, max_epochs, 0.004),
            daemon=True,
        )
        thread.start()

    def _training_worker(
        self,
        data: list[tuple[list[float], list[float]]],
        lr: float,
        max_epochs: int,
        target_error: float,
    ) -> None:
        """Фоновый поток обучения по алгоритму обратного распространения ошибки."""
        self.nn.reset_weights()
        history: list[float] = []
        epoch = 0
        global_error = 1.0

        while epoch < max_epochs and global_error > target_error:
            epoch += 1
            random.shuffle(data)
            epoch_mse = 0.0
            for inputs, targets in data:
                epoch_mse += self.nn.train_sample(inputs, targets, lr)
            global_error = epoch_mse / len(data)
            history.append(global_error)

            if epoch % 5 == 0 or epoch == max_epochs or global_error <= target_error:
                pct = min(100.0, epoch / max_epochs * 100.0)
                self.root.after(
                    0,
                    self._on_train_progress,
                    epoch,
                    max_epochs,
                    global_error,
                    pct,
                )

        self._save_weights()
        self.root.after(0, self._on_train_finished, epoch, global_error, history)

    def _on_train_progress(
        self, epoch: int, max_epochs: int, mse: float, pct: float
    ) -> None:
        self.train_progress["value"] = pct
        self.lbl_status.config(
            text=f"Эпоха {epoch}/{max_epochs}, ошибка MSE: {mse:.5f}"
        )

    def _on_train_finished(
        self, epoch: int, mse: float, history: list[float]
    ) -> None:
        self.is_training = False
        self.loss_history = history
        self.train_progress["value"] = 100
        self._set_controls_state(True)
        self.lbl_status.config(
            text=f"Обучение завершено (эпох: {epoch}, MSE: {mse:.5f})"
        )
        self._draw_loss_plot()

    # ------------------------------------------------------------------------
    # Визуализация архитектуры сети и графика ошибки
    # ------------------------------------------------------------------------

    def _draw_architecture_diagram(self) -> None:
        """Рисует визуальную схему слоёв, нейронов и связей персептрона."""
        c = self.arch_canvas
        c.delete("all")

        layers_info = [
            ("Входной слой\n(400 нейронов: 20×20)", 10, 120, "#d9eaf7", "#2b6cb0", True),
            ("Скрытый слой\n(32 нейрона, Sigmoid)", 8, 410, "#e6f4ea", "#2f855a", True),
            ("Выходной слой\n(8 нейронов, Sigmoid)", 8, 700, "#feebc8", "#c05621", False),
        ]

        coords_per_layer: list[list[tuple[int, int]]] = []
        for idx, (title, vis_count, x, fill, outline, has_dots) in enumerate(layers_info):
            c.create_text(
                x, 22, text=title, font=("Segoe UI", 9, "bold"), justify="center"
            )
            pts = []
            top_y = 55
            step_y = 18 if vis_count == 10 else 21
            for i in range(vis_count):
                # Оставляем разрыв посередине для многоточия в больших слоях
                if has_dots and i == vis_count // 2:
                    c.create_text(x, top_y + i * step_y, text="⋮", font=("Segoe UI", 12))
                    continue
                y = top_y + i * step_y
                pts.append((x, y))
            coords_per_layer.append(pts)

        # Сначала рисуем синаптические связи между слоями
        for l_idx in range(len(coords_per_layer) - 1):
            for x0, y0 in coords_per_layer[l_idx]:
                for x1, y1 in coords_per_layer[l_idx + 1]:
                    c.create_line(x0, y0, x1, y1, fill="#cbd5e0", width=1)

        # Затем поверх связей рисуем нейроны и подписи выходных классов
        for l_idx, (_, _, _, fill, outline, _) in enumerate(layers_info):
            for n_idx, (x, y) in enumerate(coords_per_layer[l_idx]):
                r = 7
                c.create_oval(
                    x - r, y - r, x + r, y + r, fill=fill, outline=outline, width=1.5
                )
                if l_idx == 2:
                    c.create_text(
                        x + 14,
                        y,
                        text=CLASSES[n_idx],
                        anchor="w",
                        font=("Segoe UI", 8),
                    )

    def _draw_loss_plot(self) -> None:
        """Строит график снижения глобальной ошибки (MSE) в процессе обучения."""
        c = self.loss_canvas
        c.delete("all")

        w, h = 820, 190
        pad_l, pad_r, pad_t, pad_b = 65, 25, 20, 35

        # Оси координат
        c.create_line(pad_l, pad_t, pad_l, h - pad_b, width=1.5)
        c.create_line(pad_l, h - pad_b, w - pad_r, h - pad_b, width=1.5)
        c.create_text(pad_l - 10, pad_t, text="MSE", anchor="e", font=("Segoe UI", 8))
        c.create_text(w - pad_r, h - pad_b + 18, text="Эпоха", anchor="e", font=("Segoe UI", 8))

        if len(self.loss_history) < 2:
            c.create_text(
                w // 2,
                h // 2,
                text="Нажмите «Обучить нейросеть» на первой вкладке для построения графика",
                fill="#666666",
                font=("Segoe UI", 10),
            )
            return

        max_loss = max(self.loss_history)
        min_loss = min(self.loss_history)
        span = max(max_loss - min_loss, 1e-6)
        n = len(self.loss_history)

        c.create_text(pad_l - 6, pad_t + 5, text=f"{max_loss:.4f}", anchor="e", font=("Segoe UI", 8))
        c.create_text(pad_l - 6, h - pad_b, text=f"{min_loss:.4f}", anchor="e", font=("Segoe UI", 8))
        c.create_text(pad_l, h - pad_b + 15, text="1", font=("Segoe UI", 8))
        c.create_text(w - pad_r - 30, h - pad_b + 15, text=str(n), font=("Segoe UI", 8))

        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b

        points = []
        for i, loss in enumerate(self.loss_history):
            x = pad_l + (i / (n - 1)) * plot_w
            y = pad_t + (1.0 - (loss - min_loss) / span) * plot_h
            points.extend((x, y))

        c.create_line(*points, fill="#2b6cb0", width=2, smooth=False)


if __name__ == "__main__":
    root = tk.Tk()
    app = PatternRecognitionApp(root)
    root.mainloop()