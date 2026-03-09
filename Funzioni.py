import numpy as np
import matplotlib.pyplot as plt
from scipy import fft
import soundfile as sf

def dati(indirizzo):
	"""
	Legge un file audio (.wav) o un file di testo (.txt).
	Se .txt, calcola il samplerate dalla colonna del tempo.
	"""
	
	# Controllo l'estensione del file trasformandola in minuscolo
	if indirizzo.lower().endswith('.wav'):
		data, samplerate = sf.read(indirizzo)
		# Gestione Mono/Stereo per i file wav
		if data.ndim == 2:
			canale1 = data[:, 0]
			canale2 = data[:, 1]
		else:
			canale1 = data
			canale2 = None
		return canale1, canale2, samplerate

	elif indirizzo.lower().endswith('.txt'):
		# Carichiamo le due colonne: tempo e ampiezza
		data = np.loadtxt(indirizzo, skiprows=1)
		tempo = data[:, 0]
		canale1 = data[:, 1]
		
		# Calcolo samplerate: 1 / (differenza tra i primi due tempi)
		dt = tempo[1] - tempo[0]
		samplerate = 1.0 / dt
		
		# Restituiamo None per il secondo canale
		return canale1, None, samplerate
	
	else:
		raise ValueError("Formato file non supportato. Usa .wav o .txt")


def plot_wave(canale, samplerate):
	
	"""
	Visualizza l'andamento temporale (forma d'onda) del segnale audio.
	
	Parametri:
	canale (ndarray): Vettore dei campioni del segnale.
	samplerate (int): Frequenza di campionamento in Hz.
	"""
	
	tempi = np.linspace(0, len(canale) / samplerate, num=len(canale))
	plt.figure(figsize=(10, 4))
	plt.plot(tempi, canale)
	plt.title('Waveform', fontsize=12, fontweight='bold')
	plt.xlabel("Tempo [s]", fontsize=12)
	plt.ylabel("Ampiezza [u.a.]", fontsize=12)
	plt.grid(True)
	plt.show()

def trasformata(canale, samplerate):
	"""
	Calcola la Trasformata di Fourier Reale (RFFT) e il vettore delle frequenze.
	
	Parametri:
	canale (ndarray): Il segnale nel dominio del tempo.
	samplerate (int): Frequenza di campionamento in Hz.
	
	Ritorna:
	X (ndarray): Coefficienti complessi della trasformata.
	f (ndarray): Vettore delle frequenze corrispondenti in Hz.
	"""
	X = fft.rfft(canale)
	f = fft.rfftfreq(len(canale), d=1/samplerate)
	
	return X, f

def plot_coeff(X, f):
	
	"""
	Genera i grafici dei coefficienti (Reale/Immaginario) e degli spettri (Potenza/Fase).
	
	Parametri:
	X (ndarray): Coefficienti complessi della trasformata.
	f (ndarray): Vettore delle frequenze in Hz.
	"""
	
	PotX = np.abs(X)**2
	FaseX = np.angle(X)
	
	# Primo set: Reale e Immaginario
	fig1, ax1 = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
	fig1.suptitle('Coefficienti di Fourier (Re/Im)', fontsize=14, fontweight='bold')
	
	ax1[0].plot(f, X.real, color='green')
	ax1[0].set_ylabel(r'Re($X_k$)')
	ax1[1].plot(f, X.imag, color='blue')
	ax1[1].set_ylabel(r'Im($X_k$)')
	ax1[1].set_xlabel('Frequenza [Hz]')
	plt.show()

	# Secondo set: Potenza e Fase
	fig2, ax2 = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
	fig2.suptitle('Spettri di Potenza e Fase', fontsize=14, fontweight='bold')
	
	ax2[0].plot(f, PotX, color='red')
	ax2[0].set_ylabel('Potenza [u.a.]')
	ax2[1].plot(f, FaseX, color='purple')
	ax2[1].set_ylabel('Fase [rad]')
	ax2[1].set_xlabel('Frequenza [Hz]')
	plt.show()

def sintesi_manuale(X, samplerate):
	
	"""
	Ricostruisce il segnale sommando manualmente le singole armoniche (coseni).
	
	Parametri:
	X (ndarray): Coefficienti complessi della trasformata.
	samplerate (int): Frequenza di campionamento in Hz.
	
	Ritorna:
	t (ndarray): Vettore dei tempi della ricostruzione.
	segnale_ricostruito (ndarray): Segnale ottenuto dalla somma dei coseni.
	"""
	
	# Ricavo la lunghezza del segnale originale N
	# Per una rfft, N = 2 * (len(X) - 1)
	N = (len(X) - 1) * 2
	f0 = samplerate / N
	
	# Vettore tempo per l'intera durata
	t = np.arange(N) / samplerate
	
	# Partiamo dalla componente DC (frequenza 0)
	# Normalizzata per il numero di campioni N
	segnale_ricostruito = np.full(len(t), X[0].real / N)
	
	# Ciclo for per sommare ogni singola armonica
	for i in range(1, len(X)):
		ampiezza = (np.abs(X[i]) * 2) / N
		fase = np.angle(X[i])
		frequenza = i * f0
		
		# Somma del contributo armonico k-esimo
		segnale_ricostruito += ampiezza * np.cos(2 * np.pi * frequenza * t + fase)
		
	return t, segnale_ricostruito
	

def sintesi_fft(X, samplerate):
	
	"""
	Ricostruisce il segnale e il vettore tempo usando l'algoritmo IFFT.
	Calcola automaticamente la lunghezza del segnale (N) assumendo che sia pari.
	
	Parametri:
	X (ndarray): Coefficienti complessi della trasformata (output di rfft).
	samplerate (int): Frequenza di campionamento in Hz.
	
	Ritorna:
	t (ndarray): Vettore dei tempi della ricostruzione.
	sintesi (ndarray): Il segnale ricostruito nel dominio del tempo.
	"""
	
	# Calcolo automatico di N (lunghezza originale del segnale)
	# Nota: assume che il segnale originale avesse un numero di campioni pari
	N = (len(X) - 1) * 2
	
	# Ricostruzione del segnale tramite IFFT reale
	sintesi = np.fft.irfft(X, n=N)
	
	# Generazione del vettore tempo corrispondente
	t = np.arange(N) / samplerate
	
	return t, sintesi
	
	
def rimuovi_rumore_automatico(X, tolleranza=7):
	
	"""
	Identifica e azzera i picchi di rumore sopra una certa soglia statistica.
	"""
	
	# Calcolo ampiezze
	ampiezze = np.abs(X)
	
	# Calcolo soglia: media + (tolleranza * deviazione standard)
	media = np.mean(ampiezze)
	dev_std = np.std(ampiezze)
	soglia = media + (tolleranza * dev_std)
	
	# Creazione maschera: True dove il segnale è "normale"
	# Usiamo una copia per non modificare l'originale se serve
	X_pulito = X.copy()
	
	# Identifica gli indici sopra soglia
	indici_rumore = ampiezze > soglia
	
	# Azzera i picchi
	X_pulito[indici_rumore] = 0
	
	return X_pulito
	
	
	
def picchi():
	
	"""
	Identificare i picchi e restituire la larghezza di banda
	"""
	
	
	
	
	
	
	
	
	
