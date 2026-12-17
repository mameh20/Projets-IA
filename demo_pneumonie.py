#############################################################################
#                                                                           #
#        DETECTION DE PNEUMONIE SUR RADIO DU THORAX => DEMO (28 x 28)       #
#                                                                           #
#############################################################################

# Importation des modules
import glob, json, os
import numpy as np
import tensorflow as tf              # exploitation du réseau de neurones
from PIL import Image, ImageOps      # traitements sur les images

DOSSIER = os.path.dirname(os.path.abspath(__file__))
DOSSIER_MODELES = os.path.join(DOSSIER, "resultats")


def charger_modeles():
  """Charge le comité de réseaux et le seuil enregistrés par le notebook."""
  chemins = sorted(glob.glob(os.path.join(DOSSIER_MODELES, "cnn_pneumonie_*.keras")))
  if not chemins:
    raise FileNotFoundError("Aucun modèle trouvé dans resultats/. Exécutez d'abord la cellule "
                            "« Sauvegarde du modèle pour la démo » du notebook.")
  modeles = [tf.keras.models.load_model(c) for c in chemins]
  with open(os.path.join(DOSSIER_MODELES, "seuil_pneumonie.json"), encoding="utf-8") as f:
    seuil = float(json.load(f)["seuil"])
  return modeles, seuil


def preparer_image(img_pil):
  """Même mise en forme que PneumoniaMNIST : niveaux de gris, carré centré, 28 x 28."""
  img = img_pil.convert("L")                              # niveaux de gris
  w, h = img.size
  cote = min(w, h)                                        # recadrage carré au centre
  gauche, haut = (w - cote) // 2, (h - cote) // 2
  img = img.crop((gauche, haut, gauche + cote, haut + cote))
  img28 = img.resize((28, 28), Image.BICUBIC)             # réduction à 28 x 28
  # Pas d'inversion noir/blanc ici (contrairement aux chiffres dessinés) :
  # une radio standard a déjà les os clairs sur fond sombre, comme dans les données d'entraînement.
  tableau = np.asarray(img28, dtype="float32") / 255.0    # pixels entre 0 et 1
  return img28, tableau.reshape(1, 28, 28, 1)


def predire(modeles, seuil, img_pil):
  """Renvoie (probabilité de pneumonie, verdict, image 28 x 28 vue par le réseau)."""
  img28, x = preparer_image(img_pil)
  proba = float(np.mean([m.predict(x, verbose=0)[0, 0] for m in modeles]))   # moyenne du comité
  verdict = "PNEUMONIE" if proba >= seuil else "NORMALE"
  return proba, verdict, img28


def main():
  import tkinter as tk                                    # interface graphique
  from tkinter import filedialog, messagebox
  from PIL import ImageTk

  modeles, seuil = charger_modeles()

  # Création de la fenêtre principale (Window Root)
  W_Root = tk.Tk()
  W_Root.title('Détection de pneumonie sur radio du thorax')
  W_Root.resizable(False, False)
  W_Root.configure(bg="darkgrey")

  # Zone pour afficher la radio choisie
  C_Image = tk.Canvas(W_Root, width=400, height=400, bg='black')
  C_Image.pack(side=tk.LEFT, padx=10, pady=10)
  C_Image.create_text(200, 200, text="Ouvrez une radio\n(PNG ou JPEG)", fill="white", font=('Arial', 16))

  images_tk = {}                                          # garde les images en mémoire (sinon Tk les efface)

  def Fct_Ouvrir():
    chemin = filedialog.askopenfilename(title="Choisir une radio du thorax",
                                        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
    if not chemin:
      return
    try:
      img = Image.open(chemin)
      img.load()
    except Exception as erreur:
      messagebox.showerror("Image illisible", str(erreur))
      return
    # Affichage de la radio d'origine (réduite pour tenir dans le cadre)
    affichee = ImageOps.contain(img.convert("L"), (400, 400))
    images_tk["radio"] = ImageTk.PhotoImage(affichee)
    C_Image.delete(tk.ALL)
    C_Image.create_image(200, 200, image=images_tk["radio"])
    # Calcul et affichage de la conclusion
    proba, verdict, img28 = predire(modeles, seuil, img)
    images_tk["vue"] = ImageTk.PhotoImage(img28.resize((140, 140), Image.NEAREST))
    L_Vue.configure(image=images_tk["vue"])
    L_Conclusion["text"] = verdict
    L_Conclusion["fg"] = "#D9534F" if verdict == "PNEUMONIE" else "#0F7C8C"
    L_Proba["text"] = 'Probabilité de pneumonie : {:.1f} %'.format(100 * proba)
    confiance = proba if verdict == "PNEUMONIE" else 1 - proba    # confiance dans le verdict affiché
    L_Confiance["text"] = 'Confiance : {:.0f} %'.format(100 * confiance)
    L_Confiance["fg"] = "black" if confiance >= 0.80 else "#D9534F"   # rouge si le réseau hésite

  def Fct_Effacer():
     # Titre
 # tk.Label(W_Root, font=('Arial', 16, 'bold'), bg='darkgrey', fg='#7a0000', wraplength=220, justify='center',
         
      #text="Détection d'une Pneumonie").pack(padx=10, pady=10)
    
    C_Image.delete(tk.ALL)
    C_Image.create_text(200, 200, text="Ouvrez une radio\n(PNG ou JPEG)", fill="white", font=('Arial', 16))
    L_Vue.configure(image="")
    L_Conclusion["text"] = '?'
    L_Conclusion["fg"] = "black"
    L_Proba["text"] = 'Probabilité de pneumonie : ?'
    L_Confiance["text"] = 'Confiance : ?'
    L_Confiance["fg"] = "black"

    
  # Bouton pour ouvrir une radio
  B_Ouvrir = tk.Button(W_Root, font=('Arial', 12, 'bold'), text="OUVRIR UNE RADIO", command=Fct_Ouvrir)
  B_Ouvrir.pack(ipady=10, padx=10, pady=10, expand=True, fill=tk.X)

  # Cadre pour délimiter la zone de reconnaissance
  F_Reco = tk.Frame(bg='white', bd=3, relief='ridge')
  F_Reco.pack(padx=10, pady=10, expand=True, fill=tk.X)

  tk.Label(F_Reco, font=('Arial', 11, 'italic'), bg='white', text="Ce que voit le réseau (28 x 28)").pack(pady=(10, 0))
  L_Vue = tk.Label(F_Reco, bg='white')
  L_Vue.pack(pady=5)
  L_Conclusion = tk.Label(F_Reco, font=('Arial', 28, 'bold'), bg='white', text='?')
  L_Conclusion.pack(pady=10, expand=True)
  L_Proba = tk.Label(F_Reco, font=('Arial', 12, 'italic'), bg='white', text='Probabilité de pneumonie : ?')
  L_Proba.pack(pady=5, expand=True)
  L_Confiance = tk.Label(F_Reco, font=('Arial', 14, 'bold'), bg='white', text='Confiance : ?')
  L_Confiance.pack(pady=5, expand=True)
  tk.Label(F_Reco, font=('Arial', 10), bg='white', text='Seuil de décision : {:.2f}'.format(seuil)).pack(pady=(0, 10))

  

  B_Effacer = tk.Button(W_Root, font=('Arial', 12, 'bold'), text="EFFACER", command=Fct_Effacer)
  B_Effacer.pack(ipady=10, padx=10, pady=5, expand=True, fill=tk.X)
  B_Quitter = tk.Button(W_Root, font=('Arial', 12, 'bold'), text='QUITTER', command=W_Root.destroy)
  B_Quitter.pack(ipady=10, padx=10, pady=10, expand=True, fill=tk.X)

  # Gestion de la fenêtre principale
  W_Root.mainloop()


if __name__ == "__main__":
  main()
