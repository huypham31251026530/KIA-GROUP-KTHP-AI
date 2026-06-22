import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import sqlite3
import json
import qrcode
from PIL import Image, ImageOps
from datetime import datetime
import io


# CONFIG

st.set_page_config(
    page_title="Smart Canteen",
    layout="wide"
)


# LOAD MODEL

model = tf.keras.models.load_model("food_model.keras")
class_names = np.load("class_names.npy", allow_pickle=True)


# LOAD PRICE TABLE

with open("price_table.json", encoding="utf-8") as f:
    price_table = json.load(f)


# DATABASE

conn = sqlite3.connect("canteen.db", check_same_thread=False)

conn.execute("""
CREATE TABLE IF NOT EXISTS transactions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT,
    datetime TEXT,
    items TEXT,
    total INTEGER
)
""")

conn.commit()
# SESSION STATE
if "bill" not in st.session_state:
    st.session_state.bill = []

# CROP BOXES
CROP_BOXES = {
    "Món 1": (50, 50, 520, 488),
    "Món 2": (541, 0, 1082, 488),
    "Món 3": (0, 488, 360, 976),
    "Món 4": (360, 488, 721, 976),
    "Món 5": (721, 488, 1082, 976)
}

# PREDICT FUNCTION
def predict_food(img):

    img = img.resize((224, 224))

    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)

    idx = np.argmax(pred)

    confidence = np.max(pred)

    return class_names[idx], confidence


# SIDEBAR
st.sidebar.title("Smart Canteen")

student_id = st.sidebar.text_input(
    "Mã số sinh viên/SĐT"
)

page = st.sidebar.radio(
    "Chức năng",
    [
        "Nhận diện món ăn",
        "Bill",
        "Lịch sử giao dịch"
    ]
)

# NHẬN DIỆN
if page == "Nhận diện món ăn":

    st.title("Nhận diện món ăn")

    uploaded_file = st.file_uploader(
        "Upload ảnh khay cơm",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        st.write("Kích thước ảnh:", image.size)

        st.image(image, use_container_width=True)

        if st.button("Nhận diện"):

            if student_id.strip() == "":
                st.error("Vui lòng nhập MSSV/SĐT")
                st.stop()

            st.session_state.bill = []
# TÍNH CROP THEO KÍCH THƯỚC ẢNH
            w, h = image.size

            CROP_BOXES = {
                "Món 1": (
                        int(w * 0.1),
                        int(h * 0.1),
                        int(w * 0.5),
                        int(h * 0.55)
                ),

                "Món 2": (
                        int(w * 0.55),
                        int(h * 0.00),
                        int(w * 1.00),
                        int(h * 0.55)
                ),

                "Món 3": (
                        int(w * 0.07),
                        int(h * 0.59),
                        int(w * 0.35),
                        int(h * 0.9)
                ),

                "Món 4": (
                        int(w * 0.37),
                        int(h * 0.61),
                        int(w * 0.63),
                        int(h * 0.9)
                ),

                "Món 5": (
                        int(w * 0.65),
                        int(h * 0.60),
                        int(w * 0.95),
                        int(h * 0.90)
                )
            }
            st.subheader("Kết quả")

            cols = st.columns(5)

            for i, (region, box) in enumerate(CROP_BOXES.items()):

                x1, y1, x2, y2 = box

                crop = image.crop((x1, y1, x2, y2))

                food, conf = predict_food(crop)

                price = price_table.get(food, 0)

                st.session_state.bill.append({
                    "food": food,
                    "price": price
                })

                with cols[i]:

                    st.image(
                            crop,
                            caption=f"{region} - {crop.size}",
                            use_container_width=True
                    )

                    st.success(food)                   

                    st.write(f"Giá: {price:,} VNĐ")

# BILL

elif page == "Bill":

    st.title("Bill")

    if len(st.session_state.bill) == 0:

        st.info("Chưa có món ăn")

    else:

        bill_df = pd.DataFrame(st.session_state.bill)

        bill_df.columns = [
            "Món ăn",
            "Giá"
        ]

        st.dataframe(
            bill_df,
            use_container_width=True
        )

        total = bill_df["Giá"].sum()

        st.subheader(
            f"Tổng tiền: {total:,} VNĐ"
        )
        st.markdown("---")
        receipt = f"""
            SMART CANTEEN
=========================================
Ngày: {datetime.now().strftime("%d/%m/%Y %H:%M:%S")}
MSSV/SĐT: {student_id}
=========================================
{"STT":<5}{"Món":<25}{"Giá":>7}
-----------------------------------------
"""

        for i, row in enumerate(st.session_state.bill, start=1):
            receipt += (
                f"{i:<5}"
                f"{row['food']:<25}"
                f"{row['price']:>10,}đ\n"
        )

        receipt += "=========================================\n"
        receipt += f"{'TỔNG CỘNG':<30}{total:>10,}đ\n"
        receipt += "=========================================\n"
        receipt += "            CẢM ƠN QUÝ KHÁCH!\n"
        receipt += "========================================="

        st.code(receipt)
        st.download_button(
            label="Tải hóa đơn",
            data=receipt,
            file_name=f"receipt_{student_id}.txt",
            mime="text/plain"
        )
        if st.button("Thanh toán"):

            if student_id.strip() == "":
                st.error("Vui lòng nhập MSSV")
                st.stop()

            items = "\n".join([
                f"{row['food']} - {row['price']}"
                for row in st.session_state.bill
            ])

            st.subheader("QR Thanh Toán")
            st.image(
                    "my_qr.png",
                     width=300
              )
            st.caption(
"Vui lòng quét mã QR để thanh toán."
        )
            st.info(
            f"""
                Ngân hàng: MB Bank

                Chủ tài khoản: Phạm Phùng Gia Huy

                STK: 0374921749

                Số tiền cần chuyển:
                {total:,} VNĐ

                Nội dung chuyển khoản:
                {student_id}
            """
            )

            conn.execute(
                """
                INSERT INTO transactions(
                    student_id,
                    datetime,
                    items,
                    total
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    student_id,
                    datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    items,
                    int(total)
                )
            )

            conn.commit()
            st.session_state.bill = []


# HISTORY
elif page == "Lịch sử giao dịch":

    st.title("Lịch sử giao dịch")

    history_df = pd.read_sql_query(
        """
        SELECT
            id,
            student_id AS MSSV,
            datetime AS 'Thời gian',
            total AS 'Tổng tiền'
        FROM transactions
        ORDER BY id DESC
        """,
        conn
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    if len(history_df) > 0:

        selected_id = st.selectbox(
            "Xem chi tiết giao dịch",
            history_df["id"]
        )

        detail = conn.execute(
            """
            SELECT items
            FROM transactions
            WHERE id=?
            """,
            (int(selected_id),)
        ).fetchone()

        st.text(detail[0])


