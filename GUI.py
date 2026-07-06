import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO

import tkinter as tk
import cv2
import os
import csv
from datetime import datetime
from PIL import Image, ImageTk


class SkinDiagnosisGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("피부 진단 테스트")
        self.root.geometry("480x320")
        self.root.resizable(False, False)

        self.BG = "#EEF5F6"
        self.CARD = "#EEF5F6"
        self.MAIN = "#2F4F5F"
        self.MAIN_DARK = "#1F3743"
        self.ACCENT = "#D5E2E4"
        self.TEXT = "#253F4B"
        self.SUB_TEXT = "#6F8791"
        self.LINE = "#D7E4E7"
        self.ERROR = "#D9534F"

        self.root.configure(bg=self.BG)

        self.gender = None
        self.lang = "kr"
        self.question_index = 0
        self.question_answers = []

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.SAVE_DIR = os.path.join(BASE_DIR, "skin_images")
        os.makedirs(self.SAVE_DIR, exist_ok=True)

        self.PRODUCT_DIR = os.path.join(BASE_DIR, "product")

        self.CSV_PATH = os.path.join(BASE_DIR, "skin_diagnosis_results.csv")
        self.QR_PATH = os.path.join(BASE_DIR, "qr.png")
        self.csv_saved = False

        self.MODEL_PATH = os.path.join(BASE_DIR, "skin_od_resnet18.pth")
        self.ACNE_MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
        self.DEVICE = torch.device("cpu")

        self.od_model = None
        self.od_classes = []

        self.acne_model = None
        self.acne_result = ""

        self.od_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.load_od_model()
        self.load_acne_model()

        self.camera = None
        self.camera_frame_label = None
        self.captured_frame = None
        self.camera_preview_img = None
        self.image_path = None
        self.status_label = None
        self.capture_button = None
        self.capture_count_label = None

        self.capture_count = 0
        self.image_files = []

        self.skin_type = ""
        self.skin_type_desc = ""
        self.extra_condition = ""
        self.axis_od = ""
        self.axis_sr = ""
        self.axis_pn = ""
        self.axis_wt = ""
        self.camera_scores = {}
        self.question_scores = {}
        self.recommended_cosmetics = []

        self.texts = {
            "kr": {
                "window_title": "SKIN DIAGNOSIS TEST",
                "app_title": "피부 진단 테스트",
                "start_title": "피부 진단 테스트",
                "start_subtitle": "피부 상태 분석을 시작합니다.",
                "start_btn": "시작",
                "gender_title": "성별 선택",
                "gender_subtitle": "성별을 선택하세요.",
                "male": "남자",
                "female": "여자",

                "camera_title": "피부 촬영 준비",
                "camera_wait": "3초 후 피부 촬영이 시작됩니다.",
                "camera_capture": "피부 이미지는 총 3번 촬영합니다.",
                "capture_btn": "촬영",

                "diagnosis_title": "피부 분석 중",
                "diagnosis_guide": "촬영 이미지와 문진 결과를 바탕으로\n피부 상태를 분석하고 있습니다.",

                "result_title": "피부 분석 결과",
                "gender": "성별",
                "cosmetic_title": "추천 화장품:",
                "cosmetic_1": "",
                "cosmetic_2": "",
                "cosmetic_3": "",

                "saved": "이미지 저장 완료",
                "not_saved": "이미지 저장 실패",
                "camera_error": "카메라를 열 수 없습니다.",
                "restart": "처음으로",

                "questions": [
                    {
                        "q": "연령대를 선택해 주세요.",
                        "a": ["10~20대", "30대", "40대 이상"]
                    },
                    {
                        "q": "평소 피부가 가렵거나 따가운 느낌을\n얼마나 자주 경험하나요?",
                        "a": ["거의 없음", "가끔 있음", "자주 있음"]
                    },
                    {
                        "q": "세안 후 또는 일상 중 피부 속당김을\n어느 정도 느끼나요?",
                        "a": ["거의 없음", "약간 있음", "강하게 있음"]
                    },
                    {
                        "q": "평소 유분, 번들거림 또는\n트러블에 대한 고민이 있나요?",
                        "a": ["거의 없음", "가끔 있음", "자주 있음"]
                    },
                    {
                        "q": "미세먼지, 자외선, 건조한 환경 등에\n자주 노출되나요?",
                        "a": ["거의 아님", "보통", "자주 노출됨"]
                    }
                ],
            },
            "en": {
                "window_title": "SKIN DIAGNOSIS TEST",
                "app_title": "SKIN DIAGNOSIS TEST",
                "start_title": "SKIN DIAGNOSIS TEST",
                "start_subtitle": "Start your personalized skin analysis.",
                "start_btn": "Start",
                "gender_title": "Select Gender",
                "gender_subtitle": "Select gender for the skin analysis record.",
                "male": "Male",
                "female": "Female",

                "camera_title": "Skin Capture Ready",
                "camera_wait": "Skin capture will start in 3 seconds.",
                "camera_capture": "Skin images are taken a total of 3 times.",
                "capture_btn": "Capture",

                "diagnosis_title": "Analyzing Skin",
                "diagnosis_guide": "Analyzing your skin condition based on\ncaptured images and questionnaire results.",

                "result_title": "Skin Analysis Result",
                "gender": "Gender",
                "cosmetic_title": "Recommended Cosmetics:",
                "cosmetic_1": "",
                "cosmetic_2": "",
                "cosmetic_3": "",

                "saved": "Image saved",
                "not_saved": "Image save failed",
                "camera_error": "Cannot open camera.",
                "restart": "Home",

                "questions": [
                    {
                        "q": "Please select your age group.",
                        "a": ["10s~20s", "30s", "40s+"]
                    },
                    {
                        "q": "How often do you experience itching\nor stinging on your skin?",
                        "a": ["Rarely", "Sometimes", "Often"]
                    },
                    {
                        "q": "How much inner dryness do you feel\nafter cleansing or during the day?",
                        "a": ["Rarely", "Mildly", "Strongly"]
                    },
                    {
                        "q": "How often are oiliness, shine,\nor breakouts a concern for you?",
                        "a": ["Rarely", "Sometimes", "Often"]
                    },
                    {
                        "q": "How often is your skin exposed to\nfine dust, UV rays, or dry environments?",
                        "a": ["Rarely", "Moderately", "Often"]
                    }
                ],
            }
        }

        self.show_start_screen()

    def t(self, key):
        return self.texts[self.lang][key]

    def clear_screen(self):
        for widget in self.root.winfo_children():
            widget.destroy()
        self.root.configure(bg=self.BG)

    def make_header(self, step=None):
        header = tk.Frame(self.root, bg=self.MAIN, height=42)
        header.pack(fill="x")
        header.pack_propagate(False)

        title = tk.Label(
            header,
            text=self.t("app_title"),
            font=("Georgia", 15, "bold"),
            bg=self.MAIN,
            fg="white"
        )
        title.pack(side="left", padx=16)

        if step is not None:
            step_label = tk.Label(
                header,
                text=f"STEP {step}/7",
                font=("Georgia", 13, "bold"),
                bg=self.MAIN,
                fg="#EAF4F7"
            )
            step_label.pack(side="right", padx=16)

    def make_card(self):
        card = tk.Frame(
            self.root,
            bg=self.CARD,
            highlightthickness=0,
            bd=0
        )
        card.pack(fill="both", expand=True, padx=0, pady=0)
        return card

    def make_button(self, parent, text, command, width=14, height=1, font_size=13):
        return tk.Button(
            parent,
            text=text,
            font=("Georgia", font_size, "bold"),
            width=width,
            height=height,
            bg=self.MAIN,
            fg="white",
            activebackground=self.MAIN_DARK,
            activeforeground="white",
            relief="flat",
            bd=0,
            command=command
        )

    def make_sub_button(self, parent, text, command):
        return tk.Button(
            parent,
            text=text,
            font=("Georgia", 11, "bold"),
            width=7,
            height=1,
            bg="#D5E2E4",
            fg=self.MAIN_DARK,
            activebackground="#D5E2E4",
            activeforeground=self.MAIN_DARK,
            relief="flat",
            bd=0,
            command=command
        )

    def select_language(self, lang):
        self.lang = lang
        self.root.title(self.t("window_title"))
        self.show_start_screen()

    def show_language_buttons(self, parent):
        lang_frame = tk.Frame(parent, bg=self.CARD)
        lang_frame.pack(pady=6)

        kr_btn = self.make_sub_button(
            lang_frame,
            "한국어",
            lambda: self.select_language("kr")
        )
        kr_btn.pack(side="left", padx=10)

        eng_btn = self.make_sub_button(
            lang_frame,
            "English",
            lambda: self.select_language("en")
        )
        eng_btn.pack(side="left", padx=10)

    def show_start_screen(self):
        self.clear_screen()
        self.make_header()

        card = self.make_card()

        center_frame = tk.Frame(card, bg=self.CARD)
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        title = tk.Label(
            center_frame,
            text=self.t("start_title"),
            font=("Georgia", 22, "bold"),
            bg=self.CARD,
            fg=self.TEXT
        )
        title.pack(pady=(0, 10))

        subtitle = tk.Label(
            center_frame,
            text=self.t("start_subtitle"),
            font=("Georgia", 13),
            bg=self.CARD,
            fg=self.SUB_TEXT,
            wraplength=360,
            justify="center"
        )
        subtitle.pack(pady=(0, 26))

        start_btn = self.make_button(
            center_frame,
            self.t("start_btn"),
            self.show_gender_screen,
            width=20,
            height=2,
            font_size=15
        )
        start_btn.pack(pady=(0, 24))

        self.show_language_buttons(center_frame)

    def show_gender_screen(self):
        self.clear_screen()
        self.make_header(step=1)
        card = self.make_card()

        content_frame = tk.Frame(card, bg=self.CARD, width=480, height=278)
        content_frame.place(relx=0.5, rely=0.5, anchor="center")
        content_frame.pack_propagate(False)

        title = tk.Label(
            content_frame,
            text=self.t("gender_title"),
            font=("Georgia", 21, "bold"),
            bg=self.CARD,
            fg=self.TEXT
        )
        title.place(relx=0.5, y=70, anchor="center")

        subtitle = tk.Label(
            content_frame,
            text=self.t("gender_subtitle"),
            font=("Georgia", 13),
            bg=self.CARD,
            fg=self.SUB_TEXT,
            wraplength=360,
            justify="center"
        )
        subtitle.place(relx=0.5, y=115, anchor="center")

        btn_frame = tk.Frame(content_frame, bg=self.CARD, width=330, height=54)
        btn_frame.place(relx=0.5, y=175, anchor="n")
        btn_frame.pack_propagate(False)

        male_btn = self.make_button(
            btn_frame,
            self.t("male"),
            lambda: self.select_gender(self.t("male")),
            width=10,
            height=2,
            font_size=15
        )
        male_btn.place(x=0, y=0, width=150, height=54)

        female_btn = self.make_button(
            btn_frame,
            self.t("female"),
            lambda: self.select_gender(self.t("female")),
            width=10,
            height=2,
            font_size=15
        )
        female_btn.place(x=180, y=0, width=150, height=54)

    def select_gender(self, gender):
        self.gender = gender
        self.question_index = 0
        self.question_answers = []
        self.csv_saved = False
        self.image_path = None

        self.capture_count = 0
        self.image_files = []

        self.skin_type = ""
        self.skin_type_desc = ""
        self.extra_condition = ""
        self.axis_od = ""
        self.axis_sr = ""
        self.axis_pn = ""
        self.axis_wt = ""
        self.camera_scores = {}
        self.question_scores = {}
        self.recommended_cosmetics = []
        self.acne_result = ""

        self.show_question_screen()

    def show_question_screen(self):
        self.clear_screen()
        self.make_header(step=2)

        card = self.make_card()

        center_frame = tk.Frame(card, bg=self.CARD)
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        questions = self.texts[self.lang]["questions"]
        current_question = questions[self.question_index]

        progress = tk.Label(
            center_frame,
            text=f"{self.question_index + 1}/{len(questions)}",
            font=("Georgia", 11, "bold"),
            bg=self.CARD,
            fg=self.MAIN
        )
        progress.pack(pady=(0, 4))

        question_label = tk.Label(
            center_frame,
            text=current_question["q"],
            font=("맑은 고딕" if self.lang == "kr" else "Georgia", 16, "bold"),
            bg=self.CARD,
            fg=self.TEXT,
            wraplength=360,
            justify="center",
            height=2,
            anchor="n"
        )
        question_label.pack(pady=(8, 18))

        for idx, answer in enumerate(current_question["a"]):
            answer_btn = self.make_button(
                center_frame,
                answer,
                lambda selected=answer, selected_idx=idx: self.select_question_answer(selected, selected_idx),
                width=22,
                height=1,
                font_size=12
            )
            answer_btn.pack(pady=5)

    def select_question_answer(self, answer, answer_index):
        questions = self.texts[self.lang]["questions"]

        self.question_answers.append({
            "question": questions[self.question_index]["q"],
            "answer": answer,
            "answer_index": answer_index
        })

        self.question_index += 1

        if self.question_index < len(questions):
            self.show_question_screen()
        else:
            self.show_camera_screen()

    def load_od_model(self):
        if not os.path.exists(self.MODEL_PATH):
            print("건성/지성 모델 파일 없음:", self.MODEL_PATH)
            return

        checkpoint = torch.load(self.MODEL_PATH, map_location=self.DEVICE)

        self.od_classes = checkpoint["classes"]

        model = models.resnet18(weights=None)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, len(self.od_classes))

        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(self.DEVICE)
        model.eval()

        self.od_model = model

        print("건성/지성 모델 로드 완료:", self.MODEL_PATH)
        print("클래스:", self.od_classes)

    def load_acne_model(self):
        if not os.path.exists(self.ACNE_MODEL_PATH):
            print("여드름 모델 파일 없음:", self.ACNE_MODEL_PATH)
            return

        self.acne_model = YOLO(self.ACNE_MODEL_PATH)
        self.acne_model.to("cpu")
        print("여드름 모델 로드 완료:", self.ACNE_MODEL_PATH)

    def predict_acne_from_images(self):
        if self.acne_model is None:
            return ""

        image_paths = []

        for file_name in self.image_files:
            image_paths.append(os.path.join(self.SAVE_DIR, file_name))

        if not image_paths and self.image_path:
            image_paths.append(self.image_path)

        if not image_paths:
            return ""

        acne_found = False

        for image_path in image_paths:
            if not os.path.exists(image_path):
                continue

            results = self.acne_model(image_path, verbose=False, device="cpu")

            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    acne_found = True

                    boxed_image = result.plot()

                    base_name, ext = os.path.splitext(image_path)
                    boxed_image_path = base_name + "_1" + ext

                    success, encoded_image = cv2.imencode(ext, boxed_image)

                    if success:
                        encoded_image.tofile(boxed_image_path)

        if acne_found:
            if self.lang == "kr":
                return "있음"
            else:
                return "Present"

        if self.lang == "kr":
            return "없음"
        else:
            return "Absent"

    def predict_od_from_images(self):
        if self.od_model is None:
            return None, 0.0

        image_paths = []

        for file_name in self.image_files:
            image_paths.append(os.path.join(self.SAVE_DIR, file_name))

        if not image_paths and self.image_path:
            image_paths.append(self.image_path)

        if not image_paths:
            return None, 0.0

        prob_sum = torch.zeros(len(self.od_classes)).to(self.DEVICE)
        valid_count = 0

        with torch.no_grad():
            for image_path in image_paths:
                if not os.path.exists(image_path):
                    continue

                image = Image.open(image_path).convert("RGB")
                image = self.od_transform(image).unsqueeze(0).to(self.DEVICE)

                output = self.od_model(image)
                probs = torch.softmax(output, dim=1)[0]

                prob_sum += probs
                valid_count += 1

        if valid_count == 0:
            return None, 0.0

        avg_probs = prob_sum / valid_count
        confidence, predicted = torch.max(avg_probs, 0)

        pred_class = self.od_classes[predicted.item()]
        confidence = confidence.item() * 100

        return pred_class, confidence

    def analyze_question_scores(self):
        scores = {
            "Sensitivity": 0,
            "Oil": 0,
            "Dry": 0,
            "Early_Aging": 0,
            "Fixed_Aging": 0,
            "Healthy": 0
        }

        # Q1. 연령대
        if len(self.question_answers) >= 1:
            age_index = self.question_answers[0]["answer_index"]

            scores["Early_Aging"] += [0, 2, 3][age_index]
            scores["Fixed_Aging"] += [0, 0, 2][age_index]

        # Q2. 가려움/따가움 빈도
        if len(self.question_answers) >= 2:
            scores["Sensitivity"] += [0, 4, 8][self.question_answers[1]["answer_index"]]

        # Q3. 속당김 강도
        if len(self.question_answers) >= 3:
            inner_dryness_score = [0, 4, 8][self.question_answers[2]["answer_index"]]
            scores["Dry"] += inner_dryness_score

            if self.question_answers[2]["answer_index"] == 2:
                scores["Sensitivity"] += 2

        # Q4. 유분/번들거림/트러블 빈도
        if len(self.question_answers) >= 4:
            scores["Oil"] += [0, 4, 8][self.question_answers[3]["answer_index"]]

        # Q5. 도심 유해환경 노출도
        if len(self.question_answers) >= 5:
            urban_score = [0, 3, 5][self.question_answers[4]["answer_index"]]

            scores["Dry"] += urban_score
            scores["Early_Aging"] += urban_score

        return scores

    def get_skin_type_desc(self, skin_type):
        desc_map_kr = {
            "Sensitivity": "극민감 · 아토피성 장벽 붕괴 피부",
            "Oil": "지성 · 과피지 · 트러블성 피부",
            "Dry": "건성 · 속당김 · 도심형 생기 부족 피부",
            "Early_Aging": "초기 노화 · 탄력 저하 피부",
            "Fixed_Aging": "고정 노화 · 진피 치밀도 저하 피부",
            "Healthy": "건강 · 유수분 균형 피부"
        }

        desc_map_en = {
            "Sensitivity": "Extreme Sensitive & Atopic",
            "Oil": "Oily & Acne-Prone",
            "Dry": "Dehydrated & Dull Urban Skin",
            "Early_Aging": "Early Aging & Fatigue",
            "Fixed_Aging": "Advanced Aging & Dermal Loss",
            "Healthy": "Healthy & Perfectly Balanced"
        }

        desc_map = desc_map_kr if self.lang == "kr" else desc_map_en
        return desc_map.get(skin_type, skin_type)

    def get_extra_condition(self):
        conditions = []

        # Q2. 가려움/따가움이 자주 있음
        if len(self.question_answers) >= 2:
            if self.question_answers[1]["answer_index"] == 2:
                if self.lang == "kr":
                    conditions.append("가려움·따가움 높음")
                else:
                    conditions.append("High itching/stinging")

        # Q3. 속당김이 강함
        if len(self.question_answers) >= 3:
            if self.question_answers[2]["answer_index"] == 2:
                if self.lang == "kr":
                    conditions.append("속당김 강함")
                else:
                    conditions.append("Strong inner dryness")

        # Q4. 유분/트러블이 자주 있음
        if len(self.question_answers) >= 4:
            if self.question_answers[3]["answer_index"] == 2:
                if self.lang == "kr":
                    conditions.append("유분·트러블 높음")
                else:
                    conditions.append("High oil/trouble")

        # Q5. 도심 유해환경 노출이 높음
        if len(self.question_answers) >= 5:
            if self.question_answers[4]["answer_index"] == 2:
                if self.lang == "kr":
                    conditions.append("도심 유해환경 노출 높음")
                else:
                    conditions.append("High urban exposure")

        return conditions

    def calculate_skin_type(self):
        pred_class, confidence = self.predict_od_from_images()

        self.camera_scores = {
            "model_result": pred_class,
            "confidence": round(confidence, 2)
        }

        self.question_scores = self.analyze_question_scores()

        # AI 건성/지성 모델 결과 반영
        if pred_class == "oil":
            self.question_scores["Oil"] += 5
            self.axis_od = "oil"
        elif pred_class == "dry":
            self.question_scores["Dry"] += 5
            self.axis_od = "dry"
        else:
            self.axis_od = ""

        self.acne_result = self.predict_acne_from_images()

        # AI 여드름 모델 결과 반영
        if self.acne_result == "있음" or self.acne_result == "Present":
            self.question_scores["Oil"] += 5

        issue_scores = {
            "Sensitivity": self.question_scores["Sensitivity"],
            "Oil": self.question_scores["Oil"],
            "Dry": self.question_scores["Dry"],
            "Early_Aging": self.question_scores["Early_Aging"],
            "Fixed_Aging": self.question_scores["Fixed_Aging"]
        }

        max_score = max(issue_scores.values())

        if max_score <= 3:
            self.skin_type = "Healthy"
        else:
            priority = [
                "Sensitivity",
                "Oil",
                "Dry",
                "Fixed_Aging",
                "Early_Aging"
            ]

            self.skin_type = max(
                priority,
                key=lambda key: (issue_scores[key], -priority.index(key))
            )

        self.skin_type_desc = self.get_skin_type_desc(self.skin_type)
        self.extra_condition = self.get_extra_condition()

        self.axis_sr = self.skin_type
        self.axis_pn = ""
        self.axis_wt = ""

        if self.acne_result == "있음" or self.acne_result == "Present":
            acne_condition = "여드름성" if self.lang == "kr" else "Acne-prone"

            if acne_condition not in self.extra_condition:
                self.extra_condition.append(acne_condition)

        self.recommended_cosmetics = []

        # 피부 타입별 기본 매칭
        if self.lang == "kr":
            if self.skin_type == "Sensitivity":
                self.recommended_cosmetics = [
                    "테라피토 큐어 로션",
                    "테라피토 큐어 크림",
                    "테라피토 인텐시브 큐어 오인트먼트"
                ]

            elif self.skin_type == "Oil":
                self.recommended_cosmetics = [
                    "테라피토 퓨어 pH 밸런싱 폼 클렌저",
                    "테라피토 큐어 로션",
                    "테라피토 마일드 선크림"
                ]

            elif self.skin_type == "Dry":
                self.recommended_cosmetics = [
                    "테라피토 크림 미스트",
                    "에이벨 센 바이탈 세럼",
                    "에이벨 센 바이탈 크림",
                    "에이벨 센 바이탈 마스크"
                ]

            elif self.skin_type == "Early_Aging":
                self.recommended_cosmetics = [
                    "릴렉사 리페어 부스팅 토너",
                    "릴렉사 리페어 모이스트 크림",
                    "에이벨 센 바이탈 마스크"
                ]

            elif self.skin_type == "Fixed_Aging":
                self.recommended_cosmetics = [
                    "릴렉사 리페어 부스팅 토너",
                    "릴렉사 리페어 앰플",
                    "릴렉사 리페어 크림"
                ]

            elif self.skin_type == "Healthy":
                self.recommended_cosmetics = [
                    "테라피토 퓨어 pH 밸런싱 폼 클렌저",
                    "에이벨 센 바이탈 세럼 & 바이탈 크림",
                    "테라피토 마일드 선크림"
                ]


        else:
            if self.skin_type == "Sensitivity":
                self.recommended_cosmetics = [
                    "Theraphyto Cure Lotion",
                    "Theraphyto Cure Cream",
                    "Theraphyto Intensive-Cure Ointment"
                ]

            elif self.skin_type == "Oil":
                self.recommended_cosmetics = [
                    "Theraphyto Pure pH Balancing Foam Cleanser",
                    "Theraphyto Cure Lotion",
                    "Theraphyto Mild Sun Cream"
                ]

            elif self.skin_type == "Dry":
                self.recommended_cosmetics = [
                    "Theraphyto Cream Mist",
                    "Abel S-en Vital Serum",
                    "Abel S-en Vital Cream",
                    "Abel S-en Vital Mask"
                ]

            elif self.skin_type == "Early_Aging":
                self.recommended_cosmetics = [
                    "Relaxa Repair Boosting Toner",
                    "Relaxa Repair Moist Cream",
                    "Abel S-en Vital Mask"
                ]

            elif self.skin_type == "Fixed_Aging":
                self.recommended_cosmetics = [
                    "Relaxa Repair Boosting Toner",
                    "Relaxa Repair Ampoule",
                    "Relaxa Repair Cream"
                ]

            elif self.skin_type == "Healthy":
                self.recommended_cosmetics = [
                    "Theraphyto Pure pH Balancing Foam Cleanser",
                    "Abel S-en Vital Serum & Vital Cream",
                    "Theraphyto Mild Sun Cream"
                ]


        if len(self.question_answers) >= 5:
            urban_exposure_answer = self.question_answers[4]["answer_index"]

            if urban_exposure_answer >= 1:
                if self.lang == "kr":
                    if "테라피토 마일드 선크림" not in self.recommended_cosmetics:
                        self.recommended_cosmetics.append("테라피토 마일드 선크림")
                else:
                    if "Theraphyto Mild Sun Cream" not in self.recommended_cosmetics:
                        self.recommended_cosmetics.append("Theraphyto Mild Sun Cream")


        self.recommended_cosmetics = list(dict.fromkeys(self.recommended_cosmetics))[:4]

        print("건성/지성 모델 결과:", pred_class, round(confidence, 2), "%")
        print("문진 점수:", self.question_scores)
        print("피부 타입:", self.skin_type, self.skin_type_desc)
        print("추천 화장품 리스트:", self.recommended_cosmetics)


    def save_result_to_csv(self):
        if self.csv_saved:
            return

        image_file = ""

        if self.image_path:
            image_file = os.path.basename(self.image_path)

        answers = [""] * 5

        for i, item in enumerate(self.question_answers):
            if i < 5:
                answers[i] = item["answer"]

        row = {
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "gender": self.gender,
            "image_file": image_file,
            "image_files": ",".join(self.image_files),
            "skin_type": self.skin_type,
            "skin_type_desc": self.skin_type_desc,
            "extra_condition": ", ".join(self.extra_condition),
            "axis_od": self.axis_od,
            "axis_sr": self.axis_sr,
            "axis_pn": self.axis_pn,
            "axis_wt": self.axis_wt,
            "camera_scores": str(self.camera_scores),
            "question_scores": str(self.question_scores),
            "acne_result": self.acne_result,
            "q1_age_group": answers[0],
            "q2_itching_stinging": answers[1],
            "q3_inner_dryness": answers[2],
            "q4_oiliness_trouble": answers[3],
            "q5_urban_exposure": answers[4],
            "cosmetic_title": self.t("cosmetic_title"),
            "cosmetic_1": self.recommended_cosmetics[0] if len(self.recommended_cosmetics) > 0 else "",
            "cosmetic_2": self.recommended_cosmetics[1] if len(self.recommended_cosmetics) > 1 else "",
            "cosmetic_3": self.recommended_cosmetics[2] if len(self.recommended_cosmetics) > 2 else ""
        }

        fieldnames = [
            "datetime",
            "gender",
            "image_file",
            "image_files",
            "skin_type",
            "skin_type_desc",
            "extra_condition",
            "axis_od",
            "axis_sr",
            "axis_pn",
            "axis_wt",
            "camera_scores",
            "question_scores",
            "acne_result",
            "q1_age_group",
            "q2_itching_stinging",
            "q3_inner_dryness",
            "q4_oiliness_trouble",
            "q5_urban_exposure",
            "cosmetic_title",
            "cosmetic_1",
            "cosmetic_2",
            "cosmetic_3"
        ]

        file_exists = os.path.exists(self.CSV_PATH)

        with open(self.CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()

            writer.writerow(row)

        self.csv_saved = True
        print("CSV 저장 완료:", self.CSV_PATH)

    def show_camera_screen(self):
        self.clear_screen()
        self.make_header(step=3)

        card = self.make_card()

        center_frame = tk.Frame(card, bg=self.CARD)
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        title = tk.Label(
            center_frame,
            text=self.t("camera_title"),
            font=("Georgia", 20, "bold"),
            bg=self.CARD,
            fg=self.TEXT
        )
        title.pack(pady=(0, 12))

        wait = tk.Label(
            center_frame,
            text=self.t("camera_wait"),
            font=("Georgia", 13),
            bg=self.CARD,
            fg=self.SUB_TEXT
        )
        wait.pack(pady=(0, 28))

        countdown_label = tk.Label(
            center_frame,
            text="3",
            font=("Georgia", 46, "bold"),
            bg=self.CARD,
            fg=self.MAIN
        )
        countdown_label.pack(pady=(0, 0))

        self.countdown(3, countdown_label, "guide")

    def countdown(self, count, label, mode):
        label.config(text=str(count))

        if count > 0:
            self.root.after(1000, lambda: self.countdown(count - 1, label, mode))
        else:
            if mode == "guide":
                self.start_camera_preview()

            elif mode == "camera":
                self.finish_camera_capture()

    def start_camera_preview(self):
        self.clear_screen()
        self.make_header(step=3)

        card = self.make_card()

        center_frame = tk.Frame(card, bg=self.CARD)
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        guide = tk.Label(
            center_frame,
            text=self.t("camera_capture"),
            font=("Georgia", 14, "bold"),
            bg=self.CARD,
            fg=self.TEXT
        )
        guide.pack(pady=(0, 6))

        self.camera_frame_label = tk.Label(
            center_frame,
            bg="#111111",
            width=300,
            height=170
        )
        self.camera_frame_label.pack(pady=(4, 6))

        self.capture_count_label = tk.Label(
            center_frame,
            text="0/3",
            font=("Georgia", 13, "bold"),
            bg="#111111",
            fg="white"
        )

        self.capture_count_label.place(
            in_=self.camera_frame_label,
            relx=0.88,
            rely=0.12,
            anchor="center"
        )

        self.capture_count_label.lift()

        self.status_label = None

        self.camera = None

        camera_candidates = [
            (0, None),
            (0, cv2.CAP_DSHOW),
            (1, None),
            (1, cv2.CAP_DSHOW)
        ]

        for cam_index, backend in camera_candidates:
            if backend is None:
                temp_camera = cv2.VideoCapture(cam_index)
            else:
                temp_camera = cv2.VideoCapture(cam_index, backend)

            if temp_camera.isOpened():
                ret, frame = temp_camera.read()

                if ret:
                    self.camera = temp_camera
                    print("카메라 연결 성공:", cam_index, backend)
                    break
                else:
                    temp_camera.release()
            else:
                temp_camera.release()

        if self.camera is None or not self.camera.isOpened():
            error_label = tk.Label(
                center_frame,
                text=self.t("camera_error"),
                font=("Georgia", 12, "bold"),
                bg=self.CARD,
                fg=self.ERROR
            )
            error_label.pack(pady=8)

            self.root.after(2000, self.run_skin_diagnosis)
            return

        self.capture_button = tk.Button(
            center_frame,
            text=self.t("capture_btn"),
            font=("Georgia", 12, "bold"),
            width=8,
            height=1,
            bg=self.MAIN,
            fg="white",
            activebackground=self.MAIN_DARK,
            activeforeground="white",
            relief="flat",
            bd=0,
            command=self.capture_with_button
        )

        self.capture_button.pack(pady=2)

        self.update_camera_frame()

    def update_camera_frame(self):
        if self.camera is None:
            return

        if not self.camera.isOpened():
            return

        ret, frame = self.camera.read()

        if ret:
            self.captured_frame = frame

            preview = cv2.resize(frame, (300, 160))
            preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)

            center_x = 300 // 2
            center_y = 160 // 2
            cross_size = 14

            cv2.line(
                preview,
                (center_x - cross_size, center_y),
                (center_x + cross_size, center_y),
                (255, 0, 0),
                2
            )

            cv2.line(
                preview,
                (center_x, center_y - cross_size),
                (center_x, center_y + cross_size),
                (255, 0, 0),
                2
            )

            image = Image.fromarray(preview)
            self.camera_preview_img = ImageTk.PhotoImage(image)

            self.camera_frame_label.config(image=self.camera_preview_img)

        if self.capture_button is not None:
            self.capture_button.lift()

        if self.capture_count_label is not None:
            self.capture_count_label.lift()

        self.root.after(30, self.update_camera_frame)

    def capture_with_button(self):
        if self.captured_frame is None:
            if self.status_label is not None:
                self.status_label.config(
                    text=self.t("not_saved"),
                    fg=self.ERROR
                )
            return

        self.capture_count += 1

        file_name = datetime.now().strftime("skin_%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
        self.image_path = os.path.join(self.SAVE_DIR, file_name)

        success, encoded_image = cv2.imencode(".jpg", self.captured_frame)

        if success:
            encoded_image.tofile(self.image_path)
            self.image_files.append(file_name)
            print("이미지 저장 완료:", self.image_path)

            if self.capture_count_label is not None:
                self.capture_count_label.config(
                    text=f"{self.capture_count}/3"
                )

            if self.status_label is not None:
                self.status_label.config(
                    text=f"{self.capture_count}/3",
                    fg=self.MAIN_DARK
                )
        else:
            print("이미지 인코딩 실패:", self.image_path)

            if self.status_label is not None:
                self.status_label.config(
                    text=self.t("not_saved"),
                    fg=self.ERROR
                )

            return

        if self.capture_count >= 3:
            if self.capture_button is not None:
                self.capture_button.config(state="disabled")

            if self.camera is not None:
                self.camera.release()
                self.camera = None

            self.root.after(500, self.run_skin_diagnosis)

    def finish_camera_capture(self):
        saved = False

        if self.camera is not None:
            if self.captured_frame is not None:
                file_name = datetime.now().strftime("skin_%Y%m%d_%H%M%S.jpg")
                self.image_path = os.path.join(self.SAVE_DIR, file_name)

                success, encoded_image = cv2.imencode(".jpg", self.captured_frame)

                if success:
                    encoded_image.tofile(self.image_path)
                    saved = True
                    print("이미지 저장 완료:", self.image_path)
                else:
                    print("이미지 인코딩 실패:", self.image_path)
            else:
                print("저장 실패: 카메라 프레임을 읽지 못했습니다.")

            self.camera.release()
            self.camera = None

        if self.status_label is not None:
            if saved:
                self.status_label.config(
                    text=self.t("saved"),
                    fg=self.MAIN_DARK
                )
            else:
                self.status_label.config(
                    text=self.t("not_saved"),
                    fg=self.ERROR
                )

        self.root.after(500, self.run_skin_diagnosis)

    def run_skin_diagnosis(self):
        self.clear_screen()
        self.make_header(step=4)

        card = self.make_card()

        center_frame = tk.Frame(card, bg=self.CARD)
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        title = tk.Label(
            center_frame,
            text=self.t("diagnosis_title"),
            font=("Georgia", 21, "bold"),
            bg=self.CARD,
            fg=self.TEXT
        )
        title.pack(pady=(0, 20))

        guide = tk.Label(
            center_frame,
            text=self.t("diagnosis_guide"),
            font=("Georgia", 12),
            bg=self.CARD,
            fg=self.SUB_TEXT,
            justify="center"
        )
        guide.pack(pady=(0, 34))

        loading = tk.Label(
            center_frame,
            text="●  ●  ●",
            font=("Georgia", 22, "bold"),
            bg=self.CARD,
            fg=self.MAIN
        )
        loading.pack(pady=(0, 0))

        self.root.after(5000, self.show_result_screen)

    def show_result_screen(self):
        self.calculate_skin_type()
        self.save_result_to_csv()

        self.clear_screen()
        self.make_header(step=5)

        card = self.make_card()

        center_frame = tk.Frame(card, bg=self.CARD)
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        title = tk.Label(
            center_frame,
            text=self.t("result_title"),
            font=("맑은 고딕" if self.lang == "kr" else "Georgia", 17, "bold"),
            bg=self.CARD,
            fg=self.TEXT
        )
        title.pack(pady=(0, 8))

        result_box = tk.Frame(
            center_frame,
            bg=self.ACCENT,
            highlightbackground=self.LINE,
            highlightthickness=1,
            width=455,
            height=175
        )
        result_box.pack(pady=(0, 10))
        result_box.pack_propagate(False)

        table_frame = tk.Frame(result_box, bg=self.ACCENT)
        table_frame.place(relx=0.5, rely=0.5, anchor="center")

        result_font = ("맑은 고딕" if self.lang == "kr" else "Georgia", 11)

        if self.lang == "kr":
            gender_title_text = "성별:"
            skin_title_text = "피부 타입:"
            extra_title_text = "보조판정:"
            extra_value_text = ", ".join(self.extra_condition)
        else:
            gender_title_text = "Gender:"
            skin_title_text = "Skin Type:"
            extra_title_text = "Additional:"
            extra_value_text = ", ".join(self.extra_condition)

        row_data = [
            (gender_title_text, self.gender),
            (skin_title_text, self.skin_type_desc)
        ]

        if self.extra_condition:
            row_data.append((extra_title_text, extra_value_text))

        for row_index, (title_text, value_text) in enumerate(row_data):
            if row_index == len(row_data) - 1:
                row_pady = (0, 0)
            else:
                row_pady = (0, 16)

            title_label = tk.Label(
                table_frame,
                text=title_text,
                font=result_font,
                bg=self.ACCENT,
                fg=self.TEXT,
                anchor="nw"
            )
            title_label.grid(
                row=row_index,
                column=0,
                sticky="nw",
                padx=(0, 24),
                pady=row_pady
            )

            value_label = tk.Label(
                table_frame,
                text=value_text,
                font=result_font,
                bg=self.ACCENT,
                fg=self.TEXT,
                justify="left",
                anchor="w"
            )
            value_label.grid(
                row=row_index,
                column=1,
                sticky="w",
                pady=row_pady
            )

        product_btn_text = "추천 화장품 보기" if self.lang == "kr" else "Recommended Products"

        product_btn = self.make_button(
            center_frame,
            product_btn_text,
            self.show_product_screen,
            width=24 if self.lang == "en" else 16,
            height=1,
            font_size=12
        )
        product_btn.pack(pady=(0, 0))
        
    def show_product_screen(self):
        self.clear_screen()
        self.make_header(step=6)

        card = self.make_card()

        center_frame = tk.Frame(card, bg=self.CARD)
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        title_text = "추천 화장품" if self.lang == "kr" else "Recommended Cosmetics"

        title = tk.Label(
            center_frame,
            text=title_text,
            font=("맑은 고딕" if self.lang == "kr" else "Georgia", 17, "bold"),
            bg=self.CARD,
            fg=self.TEXT
        )
        title.pack(pady=(0, 8))

        product_box = tk.Frame(
            center_frame,
            bg=self.ACCENT,
            highlightbackground=self.LINE,
            highlightthickness=1,
            width=455,
            height=175
        )
        product_box.pack(pady=(0, 10))
        product_box.pack_propagate(False)

        product_frame = tk.Frame(product_box, bg=self.ACCENT, width=450, height=170)
        product_frame.place(relx=0.5, rely=0.5, anchor="center")
        product_frame.pack_propagate(False)

        product_name_map = {
            "Theraphyto Cure Lotion": "테라피토 큐어 로션",
            "Theraphyto Cure Cream": "테라피토 큐어 크림",
            "Theraphyto Pure pH Balancing Foam Cleanser": "테라피토 퓨어 pH 밸런싱 폼 클렌저",
            "Theraphyto Mild Sun Cream": "테라피토 마일드 선크림",
            "Theraphyto Intensive-Cure Ointment": "테라피토 인텐시브 큐어 오인트먼트",
            "Theraphyto Cream Mist": "테라피토 크림 미스트",
            "Relaxa Repair Boosting Toner": "릴렉사 리페어 부스팅 토너",
            "Relaxa Repair Ampoule": "릴렉사 리페어 앰플",
            "Relaxa Repair Moist Cream": "릴렉사 리페어 모이스트 크림",
            "Relaxa Repair Cream": "릴렉사 리페어 크림",
            "Abel S-en Vital Serum": "에이벨 센 바이탈 세럼",
            "Abel S-en Vital Cream": "에이벨 센 바이탈 크림",
            "Abel S-en Vital Mask": "에이벨 센 바이탈 마스크",
            "Abel S-en Vital Serum & Vital Cream": "에이벨 센 바이탈 세럼"
        }

        for item in self.recommended_cosmetics:
            item_frame = tk.Frame(product_frame, bg=self.ACCENT, width=150, height=170)
            item_frame.pack(side="left", padx=0, anchor="n")
            item_frame.pack_propagate(False)

            image_area = tk.Frame(item_frame, bg=self.ACCENT, width=150, height=118)
            image_area.pack(pady=(0, 4))
            image_area.pack_propagate(False)

            product_image_path = ""
            image_file_name = product_name_map.get(item, item)

            for ext in [".png", ".jpg", ".jpeg"]:
                temp_path = os.path.join(self.PRODUCT_DIR, image_file_name + ext)

                if os.path.exists(temp_path):
                    product_image_path = temp_path
                    break

            if product_image_path:
                product_image = Image.open(product_image_path).convert("RGB")
                product_image.thumbnail((140, 118))

                product_photo = ImageTk.PhotoImage(product_image)

                image_label = tk.Label(
                    image_area,
                    image=product_photo,
                    bg=self.ACCENT,
                    bd=0,
                    highlightthickness=0
                )
                image_label.image = product_photo
                image_label.place(relx=0.5, rely=0.5, anchor="center")

            item_label = tk.Label(
                item_frame,
                text=item,
                font=("맑은 고딕" if self.lang == "kr" else "Georgia", 8, "bold"),
                bg=self.ACCENT,
                fg=self.TEXT,
                wraplength=138,
                justify="center"
            )
            item_label.pack(pady=(0, 0))

        buy_btn_text = "구매하기" if self.lang == "kr" else "Purchase"

        buy_btn = self.make_button(
            center_frame,
            buy_btn_text,
            self.show_qr_screen,
            width=14,
            height=1,
            font_size=12
        )
        buy_btn.pack(pady=(0, 0))

    def show_qr_screen(self):
        self.clear_screen()
        self.make_header(step=7)

        card = self.make_card()

        center_frame = tk.Frame(card, bg=self.CARD)
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        title_text = "구매하기" if self.lang == "kr" else "Purchase"

        title = tk.Label(
            center_frame,
            text=title_text,
            font=("맑은 고딕" if self.lang == "kr" else "Georgia", 17, "bold"),
            bg=self.CARD,
            fg=self.TEXT
        )
        title.pack(pady=(0, 8))

        if os.path.exists(self.QR_PATH):
            qr_image = Image.open(self.QR_PATH).convert("RGB")

            w, h = qr_image.size
            qr_image = qr_image.crop((8, 8, w - 8, h - 8))
            qr_image = qr_image.resize((170, 170))

            qr_photo = ImageTk.PhotoImage(qr_image)

            qr_label = tk.Label(
                center_frame,
                image=qr_photo,
                bg=self.CARD,
                bd=0,
                highlightthickness=0
            )
            qr_label.image = qr_photo
            qr_label.pack(pady=(0, 10))
        else:
            error_label = tk.Label(
                center_frame,
                text="qr.png 파일이 없습니다.",
                font=("맑은 고딕" if self.lang == "kr" else "Georgia", 12, "bold"),
                bg=self.CARD,
                fg=self.ERROR
            )
            error_label.pack(pady=(30, 30))

        home_btn = self.make_button(
            center_frame,
            "Home" if self.lang == "en" else "처음으로",
            self.show_start_screen,
            width=10,
            height=1,
            font_size=12
        )
        home_btn.pack(pady=(0, 0))


if __name__ == "__main__":
    root = tk.Tk()
    app = SkinDiagnosisGUI(root)
    root.mainloop()