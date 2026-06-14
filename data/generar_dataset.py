"""
Genera un dataset sintético de mensajes spam/ham (no spam) para entrenar
un clasificador de texto simple. No requiere descargar nada de internet,
por lo que el build de Docker es 100% reproducible y offline.
"""
import csv
import random

random.seed(42)

# ---- Plantillas de mensajes SPAM ----
spam_templates = [
    "¡FELICIDADES! Ganaste un {premio}. Reclama AHORA en {link}",
    "URGENTE: tu cuenta será suspendida, verifica tus datos en {link}",
    "Oferta exclusiva solo por hoy: {producto} GRATIS, click aquí {link}",
    "Has sido seleccionado para recibir {premio}. Responde YA o pierdes el premio",
    "100% GRATIS: descarga {producto} sin costo, oferta limitada {link}",
    "Tu paquete está retenido, paga {monto} para liberarlo aquí {link}",
    "Gana dinero rápido trabajando desde casa, gana hasta {monto} al día",
    "ALERTA: actividad sospechosa en tu cuenta, confirma tu contraseña en {link}",
    "Felicidades ganaste el sorteo de {premio}, envía tus datos bancarios",
    "Compra {producto} con 90% de descuento solo hoy, no te lo pierdas {link}",
    "Préstamo aprobado de {monto} sin requisitos, solicita ahora en {link}",
    "Haz click aquí para reclamar tu reembolso de {monto} inmediatamente",
    "Tu número fue elegido al azar para ganar {premio}, contesta este mensaje",
    "Última oportunidad: tu suscripción gratis a {producto} vence hoy {link}",
    "Cripto inversión segura, multiplica tu dinero x10 en 24 horas {link}",
]

premios = ["un iPhone 16", "$1000 dólares", "una laptop nueva", "un viaje a Cancún",
           "una Smart TV 55 pulgadas", "una tarjeta de regalo de Amazon", "un auto 0km"]
links = ["bit.ly/abc123", "tinyurl.com/oferta", "premio-gratis.net", "verifica-cuenta.com",
         "click-aqui.info", "ganador.online"]
productos = ["Netflix Premium", "antivirus completo", "membresía VIP", "curso de inglés",
             "software de edición", "gimnasio online"]
montos = ["$50", "$500", "$1,200", "S/200", "S/1,500", "$10,000"]

# ---- Plantillas de mensajes HAM (normales) ----
ham_templates = [
    "Hola, ¿podemos reunirnos {tiempo} para revisar el {tema}?",
    "Te envío el informe de {tema}, cualquier duda me dices",
    "Gracias por la ayuda con {tema}, quedó muy bien",
    "Recuerda que la entrega de {tema} es {tiempo}",
    "¿Tienes tiempo {tiempo} para una llamada rápida sobre {tema}?",
    "Adjunto los datos que me pediste sobre {tema}",
    "Nos vemos {tiempo} en la oficina, no olvides traer {objeto}",
    "¿Ya revisaste el correo sobre {tema}? avísame qué opinas",
    "Feliz cumpleaños! espero que tengas un gran día",
    "El profesor cambió la fecha del examen de {tema} para {tiempo}",
    "Mañana hay clase de {tema}, no olvides el {objeto}",
    "Quedamos en almorzar {tiempo}, te confirmo el lugar luego",
    "Subí los cambios al repositorio, revisa el pull request de {tema}",
    "¿Me puedes pasar tus apuntes de {tema}? los míos están incompletos",
    "Gracias por venir a la reunión, quedamos en avanzar con {tema}",
]

tiempos = ["hoy", "mañana", "el lunes", "esta tarde", "el viernes", "la próxima semana"]
temas = ["el proyecto de MLOps", "el modelo de riesgo crediticio", "la presentación",
         "el examen final", "el reporte mensual", "la base de datos", "el dashboard",
         "el pipeline de datos", "la tarea de Docker"]
objetos = ["la laptop", "el cargador", "los apuntes", "el USB", "el material impreso"]


def fill(template):
    return template.format(
        premio=random.choice(premios),
        link=random.choice(links),
        producto=random.choice(productos),
        monto=random.choice(montos),
        tiempo=random.choice(tiempos),
        tema=random.choice(temas),
        objeto=random.choice(objetos),
    )


def main():
    rows = []
    n_per_template = 12  # ~15 templates * 12 = 180 ejemplos por clase

    for t in spam_templates:
        for _ in range(n_per_template):
            rows.append({"text": fill(t), "label": "spam"})

    for t in ham_templates:
        for _ in range(n_per_template):
            rows.append({"text": fill(t), "label": "ham"})

    random.shuffle(rows)

    out_path = "data/spam_dataset.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset generado: {out_path} ({len(rows)} filas)")


if __name__ == "__main__":
    main()
