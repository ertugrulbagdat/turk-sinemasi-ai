import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import difflib 


DOSYA_YOLU = "final_dataset.csv"

class TurkSinemasiAI:
    def __init__(self, root):
        self.root = root
        self.root.title("Türk Sineması Yapay Zeka Asistanı")
        self.root.geometry("650x600")
        self.root.resizable(False, False)

        
        self.veri_hazirla()

        
        
        lbl_baslik = tk.Label(root, text="🎬 Türk Filmi Öneri Robotu", font=("Arial", 16, "bold"), fg="#D32F2F")
        lbl_baslik.pack(pady=20)

        lbl_bilgi = tk.Label(root, text="İzlediğin ve beğendiğin bir Türk filmini yaz:", font=("Arial", 10))
        lbl_bilgi.pack()

        self.film_secimi = tk.StringVar()
        self.combo = ttk.Combobox(root, textvariable=self.film_secimi, width=50)
        self.combo['values'] = sorted(self.df['Series_Title'].astype(str).tolist())
        self.combo.pack(pady=10)

        btn_bul = tk.Button(root, text="🔍 Benzerlerini Tabloda Göster", command=self.benzerleri_bul, 
                            bg="#388E3C", fg="white", font=("Arial", 11, "bold"), padx=10)
        btn_bul.pack(pady=10)

        frame_tablo = tk.Frame(root)
        frame_tablo.pack(pady=10, padx=20, fill="both", expand=True)

        scrollbar = tk.Scrollbar(frame_tablo)
        scrollbar.pack(side="right", fill="y")

        sutunlar = ("ad", "puan", "benzerlik", "konu")
        self.tablo = ttk.Treeview(frame_tablo, columns=sutunlar, show="headings", yscrollcommand=scrollbar.set)
        
        self.tablo.heading("ad", text="Film Adı")
        self.tablo.column("ad", width=200)

        self.tablo.heading("puan", text="IMDb")
        self.tablo.column("puan", width=50, anchor="center")

        self.tablo.heading("benzerlik", text="Benzerlik")
        self.tablo.column("benzerlik", width=80, anchor="center")
        
        self.tablo.heading("konu", text="Konu Özeti")
        self.tablo.column("konu", width=250)

        self.tablo.pack(fill="both", expand=True)
        scrollbar.config(command=self.tablo.yview)

        self.lbl_durum = tk.Label(root, text=f"Veritabanı: {len(self.df)} film hazır.", fg="gray", font=("Arial", 8))
        self.lbl_durum.pack(side="bottom", pady=10)

    def veri_hazirla(self):
        try:
            df = pd.read_csv(DOSYA_YOLU)
            
            df = df.rename(columns={
                "original title": "Series_Title", 
                "rating": "IMDB_Rating", 
                "plot": "Overview"
            })

            if 'plot outline' in df.columns:
                df['Overview'] = df['Overview'].fillna(df['plot outline'])
            
            df = df.dropna(subset=['Overview'])
            self.df = df.reset_index(drop=True)

            tfidf = TfidfVectorizer(stop_words='english')
            tfidf_matrix = tfidf.fit_transform(self.df['Overview'])
            
            self.cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
            self.indices = pd.Series(self.df.index, index=self.df['Series_Title']).drop_duplicates()

        except Exception as e:
            messagebox.showerror("Hata", f"Veri dosyası okunamadı: {e}")
            self.root.destroy()

    def benzerleri_bul(self):
        girilen = self.combo.get().strip()
        if not girilen: return

        if girilen in self.indices:
            hedef = girilen
        else:
            tum_filmler = self.df['Series_Title'].astype(str).tolist()
            yakinlar = difflib.get_close_matches(girilen, tum_filmler, n=1, cutoff=0.5)
            
            if yakinlar:
                if messagebox.askyesno("Düzeltme", f"'{girilen}' bulunamadı.\nBunu mu demek istediniz?: '{yakinlar[0]}'"):
                    hedef = yakinlar[0]
                    self.combo.set(hedef)
                else: return
            else:
                messagebox.showerror("Bulunamadı", "Bu isimde film bulunamadı.")
                return

        for i in self.tablo.get_children():
            self.tablo.delete(i)

        try:
            idx = self.indices[hedef]
            if isinstance(idx, pd.Series): idx = idx.iloc[0]

            sim_scores = list(enumerate(self.cosine_sim[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            top_filmler = sim_scores[1:6] 

            for i, score in top_filmler:
                row = self.df.iloc[i]
                
                ozet = str(row['Overview'])
                kisa_ozet = ozet[:60] + "..." if len(ozet) > 60 else ozet
                
                self.tablo.insert("", "end", values=(
                    row['Series_Title'],
                    row['IMDB_Rating'],
                    f"%{int(score*100)}", 
                    kisa_ozet
                ))
            
            self.lbl_durum.config(text=f"✅ '{hedef}' için {len(top_filmler)} adet benzer film listelendi.")

        except Exception as e:
            messagebox.showerror("Hata", str(e))

if __name__ == "__main__":
    root = tk.Tk()
    app = TurkSinemasiAI(root)
    root.mainloop()
