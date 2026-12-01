from dataclasses import dataclass
import os

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_CONTOUR_LENGTH = 40


class Contour:

    def __init__(self, ev):
        self.ev = np.asarray(ev, dtype=np.complex128)

    @classmethod
    def from_points(cls, points):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        z = pts[:, 0] + 1j * pts[:, 1]
        return cls(np.roll(z, -1) - z)

    def __len__(self):
        return len(self.ev)

    def equalize(self, new_count):
        count = len(self.ev)
        if count == new_count:
            return Contour(self.ev.copy())
        new_ev = np.zeros(new_count, dtype=np.complex128)
        if count > new_count:
            idx = (np.arange(count) * new_count) // count
            np.add.at(new_ev, idx, self.ev)
        else:
            index = np.arange(new_count) * count / new_count
            j = index.astype(int)
            k = index - j
            new_ev = self.ev[j] * (1 - k) + self.ev[(j + 1) % count] * k
            new_ev *= count / new_count
        return Contour(new_ev)

    def norm(self):
        return float(np.sqrt(np.sum(np.abs(self.ev) ** 2)))

    def dot(self, other):
        return complex(np.sum(self.ev * np.conj(other.ev)))

    def normalized_dot(self, other):
        return self.dot(other) / (self.norm() * other.norm())

    def normalize(self):
        n = self.norm()
        return Contour(self.ev / n if n > 0 else self.ev)

    def inter_correlation(self, other):
        return np.conj(np.fft.ifft(np.fft.fft(other.ev) * np.conj(np.fft.fft(self.ev))))

    def auto_correlation(self):
        return self.inter_correlation(self)

    def max_inter_correlation(self, other):
        icf = self.inter_correlation(other)
        m = int(np.argmax(np.abs(icf)))
        return float(np.abs(icf[m]) / (self.norm() * other.norm())), m, complex(icf[m])


def acf_descriptor(contour):
    acf = np.abs(contour.normalize().auto_correlation())
    d = acf[1:len(acf) // 2 + 1]
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


@dataclass
class Template:
    name: str
    contour: Contour
    acf_desc: np.ndarray = None
    source_area: float = 0.0
    source_perimeter: float = 0.0
    bbox: tuple = (0, 0, 0, 0)
    points: np.ndarray = None

    @classmethod
    def from_points(cls, name, points, k=DEFAULT_CONTOUR_LENGTH):
        pts = np.asarray(points).reshape(-1, 2)
        c = Contour.from_points(pts).equalize(k)
        return cls(name=name, contour=c, acf_desc=acf_descriptor(c),
                   source_area=float(cv.contourArea(pts.astype(np.float32))),
                   source_perimeter=float(cv.arcLength(pts.astype(np.float32), True)),
                   bbox=cv.boundingRect(pts.astype(np.int32)), points=pts)


@dataclass
class FoundTemplateDesc:
    sample: Template
    template: Template
    rate: float
    angle: float
    scale: float

    label: str = None

    @property
    def name(self):
        return self.template.name

    @property
    def text(self):
        return self.name if self.label is None else self.label


class TemplateFinder:
    def __init__(self, min_acf=0.90, min_icf=0.80, max_rotate_angle=45.0):
        self.min_acf = min_acf
        self.min_icf = min_icf
        self.max_rotate_angle = max_rotate_angle

    def _prepare(self, templates):
        key = (id(templates), len(templates))
        if getattr(self, "_key", None) != key:
            self._key = key
            self._acf = np.stack([t.acf_desc for t in templates])
            self._fft = np.stack([np.fft.fft(t.contour.ev) for t in templates])
            self._norm = np.array([t.contour.norm() for t in templates])

    def find(self, sample, templates):
        if not templates:
            return None
        self._prepare(templates)
        cand = np.nonzero(self._acf @ sample.acf_desc >= self.min_acf)[0]
        if len(cand) == 0:
            return None
        icf = np.conj(np.fft.ifft(self._fft[cand] * np.conj(np.fft.fft(sample.contour.ev)), axis=1))
        u = icf / (self._norm[cand, None] ** 2)
        allowed = np.abs(np.degrees(np.angle(u))) <= self.max_rotate_angle
        rates = np.where(allowed, np.abs(icf), -1.0) / (sample.contour.norm() * self._norm[cand, None])
        i, m = np.unravel_index(int(np.argmax(rates)), rates.shape)
        rate = float(rates[i, m])
        if rate < self.min_icf:
            return None
        return FoundTemplateDesc(sample, templates[cand[i]], rate,
                                 float(np.degrees(np.angle(u[i, m]))), float(np.abs(u[i, m])))


class ImageProcessor:
    def __init__(self, templates=None):
        self.templates = templates or []
        self.finder = TemplateFinder()
        self.contour_length = DEFAULT_CONTOUR_LENGTH
        self.blur = True
        self.adaptive_block_size = 31
        self.adaptive_c = 10
        self.min_contour_length = 30
        self.min_contour_area = 40
        self.max_area_fraction = 0.5
        self.postprocess = True
        self.binary = None
        self.samples = []
        self.marks = []
        self.found_templates = []

    def process_image(self, image_bgr):
        gray = cv.cvtColor(image_bgr, cv.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        if self.blur:
            gray = cv.GaussianBlur(gray, (3, 3), 0)
        block = self.adaptive_block_size | 1
        self.binary = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV,
                                           block, self.adaptive_c)
        contours, hierarchy = cv.findContours(self.binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
        h, w = gray.shape[:2]
        self.samples = []
        self.marks = []
        if hierarchy is not None:
            for cnt, hier in zip(contours, hierarchy[0]):
                if hier[3] != -1:
                    continue
                area = cv.contourArea(cnt)
                if len(cnt) < self.min_contour_length or area < self.min_contour_area:
                    if len(cnt) >= 4:
                        self.marks.append(cv.boundingRect(cnt))
                    continue
                if area > self.max_area_fraction * w * h:
                    continue
                x, y, bw, bh = cv.boundingRect(cnt)
                if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
                    continue
                self.samples.append(Template.from_points("", cnt, self.contour_length))
        found = []
        for s in list(self.samples):
            f = self.finder.find(s, self.templates)
            if f is not None:
                found.append(f)
                continue
            parts = self.split_touching(s) if s.bbox[2] > 0.6 * s.bbox[3] else None
            if parts:
                found.extend(parts)
                self.samples.extend(p.sample for p in parts)
            else:
                self.marks.append(s.bbox)
        if len(found) >= 3:
            med = float(np.median([f.sample.bbox[3] for f in found]))
            found = [f for f in found if f.sample.bbox[3] <= 2.2 * med]
            tiny = [f for f in found if f.sample.bbox[3] < 0.4 * med]
            self.marks.extend(f.sample.bbox for f in tiny)
            found = [f for f in found if f.sample.bbox[3] >= 0.4 * med]
        if self.postprocess:
            postprocess(found, self.marks)
        self.found_templates = found
        return self.found_templates

    def split_touching(self, sample, depth=0):
        x, y, w, h = sample.bbox
        if w < 8 or depth > 1:
            return None
        mask = np.zeros((h, w), np.uint8)
        cv.drawContours(mask, [sample.points.reshape(-1, 1, 2).astype(np.int32) - [x, y]], -1, 255, -1)
        roi = cv.bitwise_and(self.binary[y:y + h, x:x + w], mask)
        ink = (roi > 0).sum(axis=0)
        lo, hi = int(0.2 * w), int(0.8 * w)
        if hi - lo < 2:
            return None
        cuts = []
        for c in sorted(range(lo, hi), key=lambda c: ink[c]):
            if all(abs(c - d) > 2 for d in cuts):
                cuts.append(c)
            if len(cuts) == 6:
                break
        best = None
        for c in cuts:
            piece = roi.copy()
            piece[:, max(c - 1, 0):c + 1] = 0
            cnts, _ = cv.findContours(piece, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
            big = [cn for cn in cnts if cv.contourArea(cn) >= self.min_contour_area / 2
                   and len(cn) >= self.min_contour_length / 2]
            if len(big) != 2:
                continue
            result = []
            for cn in sorted(big, key=lambda cn: cv.boundingRect(cn)[0]):
                part = Template.from_points("", cn + [x, y], self.contour_length)
                f = self.finder.find(part, self.templates)
                if f is None and part.bbox[2] > 0.6 * part.bbox[3]:
                    sub = self.split_touching(part, depth + 1)
                    if sub:
                        result.extend(sub)
                        continue
                if f is None:
                    result = None
                    break
                result.append(f)
            if result:
                score = min(f.rate for f in result)
                if best is None or score > best[0]:
                    best = (score, result)
        return best[1] if best else None

    @staticmethod
    def to_text(found):
        out = []
        for line in group_lines([f for f in found if f.text]):
            cap = line_cap_height(line)
            s = line[0].text
            for a, b in zip(line, line[1:]):
                digits = a.text.isdigit() and b.text.isdigit()
                k = 0.55 if digits and "1" in (a.text, b.text) else SPACE_K
                s += (" " if _gap(a, b) > k * cap else "") + b.text
            out.append(s)
        return "\n".join(out)


SPACE_K = 0.3


def _cy(f):
    anchor = getattr(f, "anchor_cy", None)
    return anchor if anchor is not None else f.sample.bbox[1] + f.sample.bbox[3] / 2


def _gap(a, b):
    return b.sample.bbox[0] - (a.sample.bbox[0] + a.sample.bbox[2])


def group_lines(found):
    lines = []
    for f in sorted(found, key=lambda f: f.sample.bbox[0]):
        best = None
        for line in lines:
            tail = line[-5:]
            ref_cy = float(np.median([_cy(t) for t in tail]))
            ref_h = float(np.median([t.sample.bbox[3] for t in tail]))
            d = abs(_cy(f) - ref_cy)
            if d < 0.6 * max(ref_h, f.sample.bbox[3]) and (best is None or d < best[0]):
                best = (d, line)
        if best:
            best[1].append(f)
        else:
            lines.append([f])
    lines.sort(key=lambda line: np.mean([_cy(f) for f in line]))
    return lines


def line_cap_height(line):
    hs = np.array([f.sample.bbox[3] for f in line], dtype=float)
    return float(hs[hs <= 1.45 * np.median(hs)].max())


def _is(label, chars):
    return bool(label) and label in chars


LAT_TO_CYR = dict(zip("ABCEHKMOPTXYaceopxyn", "АВСЕНКМОРТХУасеорхуп"))
CYR_TO_LAT = {v: k for k, v in LAT_TO_CYR.items()}
LAT_TO_CYR_SOFT = {"r": "г", "u": "и", "m": "т", "k": "к", "b": "Ь"}
CYR_TO_LAT_SOFT = {"г": "r", "и": "u", "Ь": "b"}
SIZE_CASE = set("CcOoSsVvWwXxZzPpYyUu"
                "ВвГгЖжЗзИиЙйКкЛлМмНнОоПпРрСсТтУуХхШшЩщЪъЫыЬьЭэЮюЯя")
IL_LIKE = "lI1|"
CYR = set("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя")
LAT = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def _script_votes(items):
    n_cyr = sum(1 for f in items if _is(f.label, CYR)
                and f.label not in CYR_TO_LAT and f.label not in CYR_TO_LAT_SOFT)
    n_lat = sum(1 for f in items if _is(f.label, LAT)
                and f.label not in LAT_TO_CYR and f.label not in LAT_TO_CYR_SOFT)
    return n_cyr, n_lat


def postprocess(found, marks):
    for f in found:
        f.label = f.name
    text_votes = _script_votes(found)
    punct = []
    for line in group_lines(found):
        cap = line_cap_height(line)
        xs = np.array([f.sample.bbox[0] + f.sample.bbox[2] / 2 for f in line], dtype=float)
        bottoms = np.array([f.sample.bbox[1] + f.sample.bbox[3] for f in line], dtype=float)
        k, b = 0.0, float(np.median(bottoms))
        inl = np.ones(len(line), dtype=bool)
        for _ in range(3):
            inl = np.abs(bottoms - (k * xs + b)) < 0.12 * cap
            if inl.sum() >= 3 and np.ptp(xs[inl]) > 0:
                k, b = np.polyfit(xs[inl], bottoms[inl], 1)
            elif inl.any():
                k, b = 0.0, float(np.median(bottoms[inl]))
        on_base = [f for f, i in zip(line, inl) if i] or line
        cap_h = line_cap_height(on_base)

        def baseline(x):
            return k * x + b

        for f in line:
            x, y, w, h = f.sample.bbox
            base = baseline(x + w / 2)
            if h < 0.5 * cap_h and y > base - 0.3 * cap_h:
                f.label = "," if y + h > base + 0.1 * cap_h else "."
            elif h < 0.35 * cap_h:
                f.label = ""
                marks.append(f.sample.bbox)
        letters = [f for f in line if f.label]
        if not letters:
            continue

        for f in letters:
            x, y, w, h = f.sample.bbox
            above = [m for m in marks
                     if x - 0.3 * w <= m[0] + m[2] / 2 <= x + 1.3 * w
                     and y - 0.6 * cap_h <= m[1] + m[3] <= y + 0.15 * cap_h
                     and m[3] < 0.45 * cap_h]
            if not above:
                continue
            if _is(f.label, IL_LIKE):
                f.label = "i"
            elif _is(f.label, "Ии"):
                f.label = "Й"
            elif _is(f.label, "Ее"):
                f.label = "Ё"
        for a, c in zip(letters, letters[1:]):
            if not a.label or not c.label:
                continue
            gap = _gap(a, c)
            cx, cy, cw, ch = c.sample.bbox
            merge = None
            if _is(a.label, "ЬьЫыb") and _is(c.label, IL_LIKE + "()") and gap < 0.25 * cap_h:
                merge = "Ы"
            elif (a.label == "N" and _is(c.label, "oOоО0") and gap < 0.3 * cap_h
                    and baseline(cx + cw / 2) - (cy + ch) > 0.15 * cap_h):
                merge = "№"
            if merge:
                a.label, c.label = merge, ""
                ax, ay, aw, ah = a.sample.bbox
                x2, y2 = max(ax + aw, cx + cw), max(ay + ah, cy + ch)
                a.sample.bbox = (min(ax, cx), min(ay, cy), x2 - min(ax, cx), y2 - min(ay, cy))
        letters = [f for f in letters if f.label]

        x_left = min(f.sample.bbox[0] for f in letters)
        x_right = max(f.sample.bbox[0] + f.sample.bbox[2] for f in letters)
        dots = []
        for m in marks:
            mx, my, mw, mh = m
            mcx = mx + mw / 2
            if not (x_left - cap_h <= mcx <= x_right + cap_h) or mw > 0.35 * cap_h or mh > 0.45 * cap_h:
                continue
            if any(f.sample.bbox[0] < mcx < f.sample.bbox[0] + f.sample.bbox[2] for f in letters):
                continue
            base = baseline(mcx)
            if my < base and my + mh > base + 0.1 * cap_h:
                dots.append((m, ","))
            elif abs((my + mh) - base) < 0.12 * cap_h:
                dots.append((m, "."))
            elif base - 0.95 * cap_h < my < base - 0.3 * cap_h and mh < 0.25 * cap_h:
                dots.append((m, "upper"))
        line_cy = float(np.mean([_cy(f) for f in letters]))
        for m, kind in dots:
            if kind == "upper":
                continue
            mcx = m[0] + m[2] / 2
            colon = kind == "." and any(abs((u[0] + u[2] / 2) - mcx) < 0.25 * cap_h
                                        for u, kk in dots if kk == "upper")
            sym = _mark_symbol(":" if colon else kind, m)
            sym.anchor_cy = line_cy
            punct.append(sym)

        words, cur = [], [letters[0]]
        for a, c in zip(letters, letters[1:]):
            if _gap(a, c) > SPACE_K * cap_h:
                words.append(cur)
                cur = []
            cur.append(c)
        words.append(cur)

        line_votes = _script_votes(letters)
        for word in words:
            n_cyr, n_lat = _script_votes(word)
            if n_cyr == n_lat:
                n_cyr, n_lat = line_votes
            if n_cyr == n_lat:
                n_cyr, n_lat = text_votes
            digit_like = {"З": "3", "з": "3", "б": "6", "О": "0", "о": "0", "O": "0",
                          "l": "1", "I": "1", "|": "1", "j": "1"}
            real_letters = [f for f in word if f.label.isalpha() and f.label not in digit_like]
            n_digits = sum(f.label.isdigit() for f in word)
            has_number = n_digits > 0 or any(f.label == "№" for f in word)
            numeric = n_digits >= 2 and n_digits > len(word) - n_digits
            if numeric or (not real_letters and (has_number or (len(word) == 1 and word[0].label in "Ззб"))):
                for f in word:
                    f.label = digit_like.get(f.label, f.label)
                continue
            n_letters = sum(1 for f in word if _is(f.label, CYR) or _is(f.label, LAT))
            for f in word:
                if n_cyr > n_lat:
                    f.label = LAT_TO_CYR.get(f.label, LAT_TO_CYR_SOFT.get(f.label, f.label))
                    if n_letters >= 2:
                        f.label = {"0": "О", "3": "З", "6": "б"}.get(f.label, f.label)
                elif n_lat > n_cyr:
                    f.label = CYR_TO_LAT.get(f.label, CYR_TO_LAT_SOFT.get(f.label, f.label))
                    if n_letters >= 2:
                        f.label = {"0": "O"}.get(f.label, f.label)

            for i in range(1, len(word) - 1):
                if word[i].label in ("(", ")") and word[i - 1].label.isalpha() and word[i + 1].label.isalpha():
                    word[i].label = "т" if n_cyr > n_lat else "t"

            for f in word:
                if f.label not in SIZE_CASE:
                    continue
                x, y, w, h = f.sample.bbox
                top_line = baseline(x + w / 2) - cap_h
                f.label = f.label.lower() if (y - top_line) > 0.12 * cap_h else f.label.upper()
            others = [f.label for f in word if f.label.isalpha() and f.label not in ("I", "l")]
            if others:
                upper_word = sum(ch.isupper() for ch in others) > len(others) / 2
                for f in word:
                    if f.label in ("I", "l") or (upper_word and f.label == "i"):
                        f.label = "I" if upper_word else "l"
    found.extend(punct)


def _mark_symbol(ch, bbox):
    t = Template(name=ch, contour=None, bbox=tuple(int(v) for v in bbox))
    return FoundTemplateDesc(sample=t, template=t, rate=1.0, angle=0.0, scale=1.0, label=ch)


CHARSETS = {
    "Цифры 0-9": "0123456789",
    "Латиница A-Z": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "Латиница a-z": "abcdefghijklmnopqrstuvwxyz",
    "Кириллица А-Я": "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
    "Кириллица а-я": "абвгдежзийклмнопрстуфхцчшщъыьэюя",
}

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/times.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def default_fonts():
    return [f for f in FONT_CANDIDATES if os.path.exists(f)]


class TemplateGenerator:

    @staticmethod
    def generate(chars, font_paths=None, font_sizes=(100, 36), k=DEFAULT_CONTOUR_LENGTH):
        font_paths = font_paths or default_fonts()
        if not font_paths:
            raise RuntimeError("Не найден ни один TTF-шрифт — укажите путь к шрифту вручную")
        if isinstance(font_sizes, int):
            font_sizes = (font_sizes,)
        templates = []
        for font_path, font_size in [(p, s) for p in font_paths for s in font_sizes]:
            font = ImageFont.truetype(font_path, font_size)
            font_templates = []
            for ch in chars:
                if ch.isspace():
                    continue
                img = Image.new("L", (font_size * 2, font_size * 2), 0)
                ImageDraw.Draw(img).text((font_size // 2, font_size // 4), ch, fill=255, font=font)
                binary = np.array(img)
                contours, hierarchy = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
                if not contours:
                    continue
                outer = [c for c, hr in zip(contours, hierarchy[0]) if hr[3] == -1]
                main = max(outer, key=cv.contourArea)
                areas = sorted((cv.contourArea(c) for c in outer), reverse=True)
                if len(areas) > 1 and areas[1] > 0.2 * areas[0]:
                    continue
                tpl = Template.from_points(ch, main, k)
                if len(outer) > 1 and any(
                        t.contour.max_inter_correlation(tpl.contour)[0] > 0.97 for t in font_templates):
                    continue
                font_templates.append(tpl)
            templates.extend(font_templates)
        return templates
