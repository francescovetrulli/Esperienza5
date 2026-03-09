import argparse
import sys
import numpy as np
import soundfile as sf
# Importiamo tutte le funzioni dal tuo file Funzioni.py
import Funzioni as fz

def main():
	# Lista degli indirizzi dei file audio disponibili
	files = [
		"Audio_esp_5/data1.txt",
		"Audio_esp_5/data2.txt",
		"Audio_esp_5/data3.txt",
		"Audio_esp_5/diapason.wav",
		"Audio_esp_5/distorta.wav",
		"Audio_esp_5/distorta_pezzo.wav",
		"Audio_esp_5/primo.wav",
		"Audio_esp_5/pulita_difficile.wav",
		"Audio_esp_5/pulita_media.wav",
		"Audio_esp_5/pulita_pezzo.wav",
		"Audio_esp_5/pulita_semplice.wav",
		"Audio_esp_5/secondo.wav"
	]

	parser = argparse.ArgumentParser(description="Tool CLI per l'analisi di Fourier e filtraggio audio")
	
	# Scelta del file
	parser.add_argument("-i", "--index", type=int, help="Indice del file da analizzare")
	parser.add_argument("-l", "--list", action="store_true", help="Mostra la lista dei file audio disponibili")
	
	# Operazioni
	parser.add_argument("--wave", action="store_true", help="Visualizza la waveform temporale")
	parser.add_argument("--coeff", action="store_true", help="Visualizza gli spettri (Re/Im e Potenza/Fase)")
	parser.add_argument("--clean", action="store_true", help="Applica la rimozione automatica del rumore")
	parser.add_argument("--sintesi", choices=['manuale', 'fft'], help="Scegli il tipo di sintesi per ricostruire il segnale")
	parser.add_argument("--diff", action="store_true", help="Visualizza la waveform della differenza (Residuo)")
	parser.add_argument("-o", "--output", type=str, help="Nome del file .wav in cui salvare il risultato della sintesi")

	args = parser.parse_args()

	if args.list:
		print("\n--- Elenco file audio disponibili ---")
		for i, path in enumerate(files):
			print(f"[{i}] {path}")
		sys.exit()

	if args.index is None:
		print("Errore: devi specificare l'indice del file con -i [NUM]. Usa -l per la lista.")
		sys.exit()
	
	try:
		percorso = files[args.index]
	except IndexError:
		print(f"Errore: l'indice {args.index} non esiste nella lista.")
		sys.exit()

	print(f"\n> Caricamento file: {percorso}")
	c1, c2, sr = fz.dati(percorso)

	if args.wave:
		print("> Visualizzazione waveform originale...")
		fz.plot_wave(c1, sr)

	# Analisi in frequenza
	X, freq = fz.trasformata(c1, sr)

	# Filtraggio
	if args.clean:
		print("> Rimozione picchi di rumore in corso...")
		X = fz.rimuovi_rumore_automatico(X)

	if args.coeff:
		print("> Visualizzazione spettri di frequenza...")
		fz.plot_coeff(X, freq)

	# Sintesi
	segnale_sintetizzato = None
	if args.sintesi == 'manuale':
		print("> Avvio sintesi manuale...")
		_, segnale_sintetizzato = fz.sintesi_manuale(X, sr)
	elif args.sintesi == 'fft' or args.diff:
		# Se l'utente chiede la diff, forziamo la sintesi FFT che è veloce
		if not args.sintesi:
			print("> Esecuzione sintesi FFT per calcolo differenza...")
		_, segnale_sintetizzato = fz.sintesi_fft(X, sr)

	# Calcolo e Plot della differenza
	if args.diff:
		print("> Calcolo del residuo (Originale - Sintetizzato)...")
		# Assicuriamoci che abbiano la stessa lunghezza
		lunghezza = min(len(c1), len(segnale_sintetizzato))
		differenza = c1[:lunghezza] - segnale_sintetizzato[:lunghezza]
		
		print("> Visualizzazione waveform della differenza...")
		fz.plot_wave(differenza, sr)

	if segnale_sintetizzato is not None and args.output:
		print(f"> Salvataggio segnale sintetizzato in: {args.output}")
		sf.write(args.output, segnale_sintetizzato, int(sr))

	print("\nProcesso terminato.")

if __name__ == "__main__":
	main()
