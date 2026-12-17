# Detección de transacciones anómalas para auditoría continua

Proyecto de analítica con Python que busca transacciones con tarjeta fraudulentas
y, sobre todo, **evalúa de forma crítica qué tan confiable es el modelo**: un
enfoque pensado para el trabajo de auditoría y control de riesgos.

**Autor:** Sandy Antonio Ferreras Frías · Santo Domingo, RD

## Pregunta que responde
> Si un equipo de auditoría solo puede revisar una pequeña parte de las
> transacciones, ¿qué modelo le permite encontrar más fraudes, y cuánto puede
> confiar en sus resultados?

## Datos
[Credit Card Fraud Detection (ULB)](https://www.openml.org/d/1597): 284.807
transacciones de dos días de septiembre de 2013, de las cuales **492 son
fraude (0,173 %)**. Las variables `V1`–`V28` están anonimizadas (PCA); además
están `Time` y `Amount`. Los datos no se incluyen en el repositorio: el
script los descarga solo.

## Método
1. Separación 70/30 estratificada (entrenamiento / prueba).
2. **Isolation Forest** (no supervisado): detecta lo "raro" sin usar etiquetas.
3. **Regresión logística** (supervisada, con pesos por clase) como referencia.
4. Evaluación con métricas adecuadas al desbalance (PR-AUC y *revisión
   limitada*), no con exactitud.

## Resultados (conjunto de prueba: 85.443 transacciones, 148 fraudes)

| Modelo | PR-AUC | ROC-AUC |
|---|---|---|
| Azar (línea base) | 0,002 | 0,5 |
| Isolation Forest (no supervisado) | 0,188 | 0,947 |
| Regresión logística (supervisada) | **0,704** | 0,970 |

**Si solo se pueden revisar los casos de mayor riesgo:**

| Casos revisados | Isolation Forest (fraudes hallados / precisión) | Regresión logística |
|---|---|---|
| 85 (0,1 %) | 32 / 37,6 % | **72 / 84,7 %** |
| 427 (0,5 %) | 66 / 15,5 % | **123 / 28,8 %** |
| 854 (1 %) | 95 / 11,1 % | **126 / 14,8 %** (recall 85,1 %) |

![Curva precision-recall](resultados/curva_precision_recall.png)

## Evaluación crítica (lo que el modelo NO dice)
- **La exactitud engaña.** Un "modelo" que declara todo como legítimo acierta el
  99,83 % y no encuentra ningún fraude. Por eso se usa PR-AUC.
- **El ROC-AUC se ve bien, pero es optimista** con tan pocos fraudes: Isolation
  Forest tiene ROC-AUC de 0,947 y aun así su PR-AUC es solo 0,188.
- **Muchas falsas alarmas.** Incluso el mejor modelo, al revisar el 1 % de los
  casos, acierta 1 de cada ~7 alertas (precisión 14,8 %). Cada alerta tiene un
  costo de revisión humana.
- **Fraudes que se escapan:** 22 de 148 quedan fuera del 1 % de revisión. Su
  monto medio (253,42) es mayor que el de los detectados (109,02), pero con
  tan pocos casos no es una conclusión firme: habría que investigarlo.
- **Limitaciones:** el conjunto cubre solo dos días, la división es aleatoria
  (en la vida real se entrena con el pasado y se prueba con el futuro, y los
  patrones de fraude cambian), las variables están anonimizadas y no se pueden
  interpretar, y las etiquetas reales llegan tarde en producción.
- **Cuándo sirve el no supervisado:** cuando no hay etiquetas. Aquí, con
  etiquetas, el supervisado gana con claridad.

## Próximos pasos
Validación temporal, calibrar probabilidades, probar Random Forest y
Gradient Boosting, ajustar el umbral según el costo de revisar frente al costo
de un fraude no detectado, y explicar cada alerta con importancia de variables.

## Cómo ejecutarlo
```bash
pip install -r requirements.txt
python src/analisis.py
```
Genera `resultados/resultados.json` y las gráficas en `resultados/`.

**Herramientas:** Python, pandas, NumPy, scikit-learn, Matplotlib.
