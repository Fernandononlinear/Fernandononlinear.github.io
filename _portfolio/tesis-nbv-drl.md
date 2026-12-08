---
title: "Tesis: Brazo robótico con visión artificial, Deep RL y Next-Best-View"
excerpt: "La historia de mi tesis: un brazo robótico que aprende desde dónde mirar una planta de maíz. Simuladores, segmentación, octrees, impresión 3D y un robot real. ROS 2 · Isaac Sim · Isaac Lab · skrl."
collection: portfolio
permalink: /portfolio/tesis-nbv-drl/
---

**Universidad de los Andes · Tesis de Ingeniería Civil Eléctrica (2025–2026)**

*Control de un Brazo Robótico con Visión Artificial para la Exploración Inteligente de Cultivos de Maíz mediante Deep Reinforcement Learning y Next-Best-View.*

<figure class="fig">
  <img src="/images/tesis-nbv/hardware-montaje-experimento.jpg" alt="Brazo SO-ARM100 con LiDAR Seyond D1-R en el efector final, escaneando una planta">
  <figcaption>El resultado final: un brazo SO-ARM100 con un LiDAR Seyond Hummingbird D1-R en la punta, escaneando una planta con una política entrenada en simulación.</figcaption>
</figure>

Para estudiar una planta en 3D (medir sus hojas, contar mazorcas, ver cómo crece) primero hay que verla completa. El problema es que las hojas se tapan entre sí, y escanearla desde todas las posiciones posibles toma demasiado tiempo. Mi tesis parte de una pregunta simple: **¿desde dónde conviene mirar una planta para entenderla completa con la menor cantidad de vistas?**

Para responderla, entrené con **Deep Reinforcement Learning** un agente que controla un brazo robótico con un sensor **LiDAR** en la punta. En cada paso el agente observa lo que ya conoce de la planta y elige la **siguiente mejor vista** (*Next-Best-View*, NBV), la que más información nueva va a aportar. Así reduce las oclusiones y evita las vistas que no agregan nada.

Escrito así suena ordenado, pero el camino no lo fue. Esta es la historia de cómo llegué hasta ahí: herramientas que descarté, modelos que no funcionaban, una planta que aparecía de lado y un brazo que no podía con su propio sensor.

Casi toda esa historia ocurrió en el mismo lugar: frente a estos dos computadores en el laboratorio. Ahí hice todo el desarrollo, desde las primeras pruebas de simulación hasta los entrenamientos, y ahí pasé la mayor parte de mi tiempo, siempre con mi taza de café al lado.

<figure class="fig fig--narrow">
  <img src="/images/tesis-nbv/proceso/laboratorio-pcs-rog.jpg" alt="Los dos computadores ROG del laboratorio donde se desarrolló la tesis">
  <figcaption>Los computadores del laboratorio donde desarrollé toda la tesis.</figcaption>
</figure>

**Tecnologías:** ROS 2 Jazzy · NVIDIA Isaac Sim · Isaac Lab · PyTorch · skrl (PPO y DDQN) · Point Transformer v3 · OctoMap semántico · MoveIt 2 · Python · impresión 3D.

---

## 1. Elegir dónde simular: MuJoCo, Gazebo… e Isaac

Un agente de RL aprende probando miles de veces, y eso no se puede hacer con un robot real. Por eso lo primero fue elegir un **simulador**: el lugar donde el brazo, la planta y, sobre todo, el LiDAR se comportaran de forma creíble. Si el sensor simulado no se parecía al real, todo lo que aprendiera el agente no iba a servir después.

Empecé con **MuJoCo**, muy usado en robótica y RL por su física rápida. El problema fue que **no traía un LiDAR integrado y listo para usar**. Había que construirlo a mano: lanzar rayos simulados desde el sensor, calcular dónde chocaban y replicarlos con una función propia para formar la nube de puntos. Era posible, pero complicado, y no me convencía depender de un sensor armado por mí sin saber qué tan fiel era.

<figure class="fig fig--medium">
  <img src="/images/tesis-nbv/historia/mujoco-simulador.jpg" alt="Primeras pruebas con el simulador de MuJoCo">
  <figcaption>Primeras pruebas con MuJoCo (julio 2025). Lo primero fue lograr cargar un modelo.</figcaption>
</figure>

Después probé **Gazebo**, el simulador clásico del ecosistema ROS. Ahí sí pude poner una planta y un brazo en la escena y obtener una nube de puntos de un LiDAR simulado. Pero las nubes salían en capas muy separadas y poco densas, y para el entrenamiento masivo que necesitaba se quedaba corto.

<div class="fig-row fig-row--wide">
  <figure class="fig">
    <img src="/images/tesis-nbv/historia/gazebo-planta-brazo.jpg" alt="Planta y brazo en Gazebo">
    <figcaption>Una planta y un brazo en Gazebo.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/historia/gazebo-lidar-rviz.jpg" alt="Nube de puntos del LiDAR de Gazebo en RViz">
    <figcaption>La nube del LiDAR de Gazebo vista en RViz: capas separadas y poca densidad.</figcaption>
  </figure>
</div>

Mucho tiempo después nos decidimos por **NVIDIA Isaac Sim** e **Isaac Lab**. Isaac Sim ofrece sensores LiDAR con trazado de rayos en GPU y una simulación visual mucho más realista. Isaac Lab está pensado justamente para entrenar RL con muchos entornos en paralelo. Me costó tomar la decisión, porque significaba empezar de nuevo con una herramienta que no conocía, pero a la larga hizo posible todo lo demás.

## 2. Enseñarle a un modelo qué es una planta

Para que el agente sepa qué le falta por ver, no basta con tener puntos: tiene que saber **qué es cada punto**. Si es suelo o maceta, no interesa; si es una hoja o una mazorca, sí. Por eso, mientras definía el simulador, trabajé en un **modelo de segmentación semántica** de nubes de puntos de maíz.

### Separar la planta del suelo

Empecé por lo más básico: separar la planta del suelo con métodos clásicos, sin aprendizaje. Probé **CSF** (*Cloth Simulation Filter*), que deja caer una "tela" virtual sobre la nube invertida para encontrar el suelo, y **RANSAC**, que busca el plano que mejor se ajusta a los puntos. Funcionaban para quitar el suelo, pero no distinguían tallo, hojas ni mazorcas.

<div class="fig-row fig-row--contain">
  <figure class="fig">
    <img src="/images/tesis-nbv/historia/segmentacion-csf.jpg" alt="Separación de suelo y planta con CSF">
    <figcaption>CSF: el suelo en rojo y café, la planta en verde.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/historia/segmentacion-ransac.jpg" alt="Separación de suelo y planta con RANSAC">
    <figcaption>RANSAC: uno de los primeros intentos de separar planta y suelo.</figcaption>
  </figure>
</div>

### Las primeras redes

Para separar las partes de la planta necesitaba **deep learning sobre nubes de puntos**. Probé **PointNet** y **RandLA-Net**. Era mi primer acercamiento real al machine learning, así que cada paso costaba: entender el formato de los datos, preparar el entrenamiento, esperar horas, ver que el modelo segmentaba mal y volver a empezar.

<figure class="fig">
  <img src="/images/tesis-nbv/historia/primer-entrenamiento-randlanet.jpg" alt="Primer entrenamiento del modelo de visión en la terminal">
  <figcaption>Probando uno de los primeros modelos de visión (RandLA-Net). Ver avanzar las barras era emocionante y angustiante a la vez.</figcaption>
</figure>

<div class="fig-row fig-row--contain">
  <figure class="fig">
    <img src="/images/tesis-nbv/historia/primer-modelo-segmentacion.jpg" alt="Resultado de uno de los primeros modelos de segmentación">
    <figcaption>Uno de los primeros modelos: logra separar el suelo (azul) de la planta.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/historia/pointnet-segmentacion-fallida.jpg" alt="Segmentación con PointNet sobre una nube extraída, que no funcionaba bien">
    <figcaption>PointNet sobre una nube extraída del simulador: las clases se mezclaban y no funcionaba bien.</figcaption>
  </figure>
</div>

### El problema del dataset

Una de las mayores complicaciones fue **encontrar un dataset que sirviera**. Hay muchos datasets de nubes de puntos de ciudades, autos o interiores, pero muy pocos de plantas de maíz etiquetadas por órgano, y menos aún con un formato parecido al de mi LiDAR. Pasé bastante tiempo buscando, descartando y convirtiendo formatos antes de tener algo con qué entrenar en serio.

### El modelo final

Finalmente elegí **Point Transformer v3 (PTv3)** entrenado sobre **Crops3D-Maize**. Segmenta cada escaneo en **6 clases**: suelo, tallo, hoja, espiga, mazorca y maceta. Lo comparé con PointNet sobre nubes de prueba, y la diferencia fue clara: PointNet "filtraba" etiquetas de suelo y maceta hacia las hojas inferiores, mientras que PTv3 respetaba mucho mejor los límites entre órganos.

<figure class="fig">
  <img src="/images/tesis-nbv/segmentacion-ptv3-vs-pointnet.png" alt="Comparación de ground truth, PTv3 y PointNet sobre tres nubes de maíz">
  <figcaption>Ground truth, PTv3 y PointNet sobre tres nubes de maíz. PTv3 se acerca mucho más a la referencia.</figcaption>
</figure>

## 3. Llevar la planta a Isaac

Con el modelo relativamente listo, volví a la simulación. Integré la **planta de maíz en Isaac Sim**, agregué el **LiDAR simulado** en la punta del brazo y dediqué tiempo a observar cómo se comportaba: su campo de visión, la densidad de puntos y la distancia a la que dejaba de ver. Lo configuré hasta que las nubes se parecieran a lo que esperaba del sensor real.

<div class="fig-row fig-row--wide">
  <figure class="fig">
    <img src="/images/tesis-nbv/historia/isaac-lab-primeras-pruebas-lidar.jpg" alt="Primeras pruebas del LiDAR en Isaac Lab">
    <figcaption>Primeras pruebas del LiDAR en Isaac Lab, con objetos simples.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/historia/primera-nube-isaac.jpg" alt="Primera nube de puntos extraída de Isaac">
    <figcaption>La primera nube de puntos de una planta extraída de Isaac.</figcaption>
  </figure>
</div>

<div class="fig-row fig-row--contain">
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/modelo-maiz-3d.jpg" alt="Modelo 3D de la planta de maíz">
    <figcaption>El modelo 3D de maíz usado en la simulación.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/escaneo-lidar-sim.jpg" alt="Escaneo LiDAR simulado alrededor de la planta">
    <figcaption>El LiDAR simulado barriendo la planta: el patrón de rayos rodea al objeto.</figcaption>
  </figure>
</div>

Después armé un **ambiente aislado** para entrenar: un brazo, una planta y nada más, con reglas claras de cuándo empieza y termina un episodio. Una vez que funcionó, lo **multipliqué en varios entornos paralelos**. Cada entorno es una copia independiente del brazo y la planta, y todos corren al mismo tiempo en la GPU, así que el agente junta experiencia muchísimo más rápido.

<div class="fig-row fig-row--wide">
  <figure class="fig">
    <video src="/images/tesis-nbv/historia/isaac-primer-brazo.mp4" autoplay loop muted playsinline controls></video>
    <figcaption>El primer brazo moviéndose en Isaac Sim.</figcaption>
  </figure>
  <figure class="fig">
    <video src="/images/tesis-nbv/historia/isaac-brazo-planta.mp4" autoplay loop muted playsinline controls></video>
    <figcaption>El brazo junto a su planta.</figcaption>
  </figure>
</div>

<div class="fig-row fig-row--wide">
  <figure class="fig">
    <video src="/images/tesis-nbv/historia/isaac-multiples-envs.mp4" autoplay loop muted playsinline controls></video>
    <figcaption>El ambiente replicado en varios entornos paralelos.</figcaption>
  </figure>
  <figure class="fig">
    <video src="/images/tesis-nbv/historia/isaac-envs-lidar.mp4" autoplay loop muted playsinline controls></video>
    <figcaption>Cada entorno con su LiDAR generando nubes de puntos (en verde).</figcaption>
  </figure>
</div>

<figure class="fig">
  <video src="/images/tesis-nbv/historia/isaac-campo-maiz-envs.mp4" autoplay loop muted playsinline controls></video>
  <figcaption>Varias plantas de maíz en entornos paralelos, listas para el entrenamiento.</figcaption>
</figure>

El agente no mueve el brazo libremente: en cada paso elige un índice sobre un **cilindro de 432 vistas candidatas** (36 ángulos alrededor × 12 alturas) que rodea a la planta. Así el problema se vuelve "¿cuál de estas 432 posiciones aporta más ahora?", algo que el agente puede aprender.

<figure class="fig fig--medium">
  <img src="/images/tesis-nbv/cilindro-vistas-candidatas.png" alt="Cilindro de 432 vistas candidatas alrededor de una planta de maíz, coloreadas por altura">
  <figcaption>Las 432 vistas candidatas alrededor de la planta, coloreadas por altura.</figcaption>
</figure>

## 4. Reconstruir la planta: de nvblox a OctoMap semántico

El agente necesita un **mapa de lo que ya vio** para decidir qué falta. Ese mapa tiene que actualizarse con cada escaneo y combinar las nubes tomadas desde distintas posiciones.

### El intento con nvblox

La primera idea fue usar **nvblox**, la librería de NVIDIA para reconstrucción 3D en GPU, y representar la planta mediante un **ESDF** (*Euclidean Signed Distance Field*, un campo que guarda la distancia de cada punto del espacio a la superficie más cercana). En teoría era ideal. En la práctica fue muy complicado de integrar con mi flujo y **definitivamente no lo logramos**. Soltar esa idea después de tanto intentarlo fue frustrante, pero nos obligó a buscar una alternativa más simple y controlable.

<figure class="fig fig--medium">
  <img src="/images/tesis-nbv/historia/nvblox-primeras-pruebas.jpg" alt="Primeras pruebas con nvblox en RViz">
  <figcaption>Primeras pruebas con nvblox en RViz. Hasta aquí llegó ese camino.</figcaption>
</figure>

### OctoMap semántico

Optamos por reconstruir directamente desde la **nube de puntos, conociendo la posición del brazo** en cada escaneo. Si sé exactamente dónde está el sensor, puedo llevar cada nube a un mismo sistema de coordenadas e ir acumulándolas en un **OctoMap semántico**: un mapa de vóxeles (cubos) organizado como árbol, donde cada vóxel guarda si está ocupado y a qué clase pertenece. Uso uno por cada entorno paralelo.

Tampoco fue fácil. La configuración en ROS de las transformaciones entre el brazo, el sensor y el mundo me dio problemas de calibración, y durante un buen tiempo **la planta aparecía de lado** en el mapa. Revisé ejes, rotaciones y frames una y otra vez hasta que quedó derecha. Ese día fue un alivio enorme.

<div class="fig-row fig-row--contain">
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/vistas-candidatas-rviz.jpg" alt="Vistas candidatas y nube de puntos en RViz">
    <figcaption>Las vistas candidatas (puntos naranjos) y la nube acumulada de la planta en RViz.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/nube-semantica-rviz.jpg" alt="Nube segmentada semánticamente en RViz">
    <figcaption>La nube ya segmentada por mi modelo: tallo y hojas en distintos colores.</figcaption>
  </figure>
</div>

Con el mapa derecho, pude aplicar mi **modelo de segmentación sobre el OctoMap**: cada escaneo se clasifica con PTv3 y sus etiquetas se integran al mapa. La observación del agente sale de este mapa semántico, no de los puntos crudos.

<div class="fig-row fig-row--portrait">
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/octree-voxeles.jpg" alt="Octree de la planta reconstruida">
    <figcaption>La planta reconstruida como octree de vóxeles.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/octree-semantico-rviz.png" alt="Octree semántico de una planta de maíz renderizado en RViz">
    <figcaption>El octree semántico final, con cada vóxel etiquetado por clase.</figcaption>
  </figure>
</div>

## 5. Por fin, entrenar

Con todas las piezas conectadas (simulador, LiDAR, segmentación y mapa) por fin pude **entrenar el agente**. Ver las primeras curvas subir fue uno de los mejores momentos de la tesis: después de meses construyendo herramientas, el agente estaba aprendiendo de verdad.

Entrené con dos algoritmos de la librería **skrl**:

- **PPO** (*Proximal Policy Optimization*): aprende directamente una política, es decir, qué probabilidad darle a cada vista.
- **DDQN** (*Double Deep Q-Network*): aprende cuánto vale cada vista en cada situación y elige la de mayor valor.

La **recompensa** le dice al agente qué es hacerlo bien. Un punto del ground truth de la planta se considera **cubierto** si algún impacto del LiDAR cae a menos de **2 cm**. La recompensa combina:

1. el **incremento de cobertura** que logró la nueva vista;
2. **hitos** al alcanzar ciertos niveles de cobertura;
3. un término de **eficiencia**, para premiar terminar en menos vistas;
4. una **penalización por revisitar** vistas ya usadas.

Un episodio se considera exitoso al llegar a **≥ 97 % de cobertura**.

<figure class="fig">
  <img src="/images/tesis-nbv/proceso/entrenamiento-ppo.jpg" alt="Curvas de entrenamiento de PPO">
  <figcaption>Curvas de distintas corridas de entrenamiento con PPO.</figcaption>
</figure>

Los primeros modelos no fueron los definitivos. Vino un largo proceso de **fine-tuning** (ajustar la recompensa, los hiperparámetros y la observación) y de **arreglar bugs** que aparecían en el camino, desde errores en el cálculo de cobertura hasta problemas de comunicación entre procesos.

El sistema completo funciona como un lazo: el agente se entrena en Isaac Lab (Python 3.11) y se comunica con el stack de percepción en ROS 2 Jazzy y con el modelo de segmentación mediante procesos auxiliares y un protocolo binario por stdin/stdout.

<figure class="fig">
  <img src="/images/tesis-nbv/arquitectura-nbv-drl.png" alt="Lazo NBV: sensor 3D, segmentación semántica, mapeo volumétrico, agente DRL, planificador de movimiento y brazo robótico">
  <figcaption>El lazo NBV: sensor 3D → segmentación semántica → mapeo volumétrico → agente DRL → planificador de movimiento → brazo robótico.</figcaption>
</figure>

## 6. Del simulador al mundo real

En paralelo al entrenamiento trabajé en llevar todo al mundo físico, con un brazo **SO-ARM100** y un LiDAR **Seyond Hummingbird D1-R**.

### MoveIt 2 en simulación

Primero probé en Isaac Sim que, usando **MoveIt 2**, el brazo pudiera **llegar a las posiciones candidatas del NBV**. No todas las vistas del cilindro son alcanzables por un brazo pequeño, así que había que verificar qué poses eran posibles y cómo planificar el movimiento entre ellas sin chocar.

<figure class="fig">
  <video src="/images/tesis-nbv/proceso/isaac-sim-brazo-vistas.mp4" autoplay loop muted playsinline controls></video>
  <figcaption>El brazo recorriendo las vistas candidatas (puntos verdes) en Isaac Sim.</figcaption>
</figure>

### El soporte del LiDAR: tres versiones

Para montar el LiDAR en la punta del brazo tuve que **diseñar un soporte en 3D**, y ahí se notó mi poca experiencia modelando. En una versión el agujero del tornillo quedaba del tamaño equivocado; en otra, la cabeza del tornillo no cabía en su espacio. Cada error significaba rediseñar, volver a imprimir y esperar. Fueron unas **3 versiones** hasta que el sensor quedó firme.

<div class="fig-row fig-row--landscape">
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/cad-brazo-lidar.jpg" alt="CAD del SO-ARM100 con el LiDAR montado">
    <figcaption>El diseño CAD del brazo con el LiDAR montado.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/cad-brazo-lateral.jpg" alt="CAD lateral del brazo">
    <figcaption>Vista lateral del ensamble.</figcaption>
  </figure>
</div>

<div class="fig-row fig-row--portrait fig-row--narrow">
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/soporte-lidar-impreso.jpg" alt="Soporte del LiDAR impreso en 3D">
    <figcaption>El soporte impreso, con sus agujeros para tornillos.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/medicion-soporte.jpg" alt="Medición del soporte del sensor">
    <figcaption>Midiendo el soporte para la siguiente iteración.</figcaption>
  </figure>
</div>

### La planta impresa (y muy delgada)

Para las pruebas reales también **imprimimos en 3D un modelo de planta de maíz**. Resultó muy delgado, y eso generaba una duda importante: ¿alcanzaría el LiDAR a poner suficientes puntos sobre una hoja tan angosta? Lo resolvimos en la **pizarra**: con el ancho de la planta, la distancia al sensor y la resolución angular del LiDAR, calculamos cuántos puntos caerían teóricamente sobre ella. También medimos la **distancia mínima real** a la que el LiDAR entregaba puntos, para no ubicar el brazo demasiado cerca.

<div class="fig-row fig-row--contain">
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/maiz-impreso-3d.jpg" alt="Planta de maíz impresa en 3D">
    <figcaption>La planta de maíz impresa en 3D.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/calculo-resolucion-lidar.jpg" alt="Cálculo en pizarra de los puntos LiDAR sobre la planta">
    <figcaption>El cálculo en pizarra: cuántos puntos caen sobre la planta según su ancho y la distancia.</figcaption>
  </figure>
</div>

### El brazo que "no podía"

Al montar el sensor, el **brazo no lograba sostener el peso del efector**. Lo primero que pensé fue que el sensor era demasiado pesado para un brazo tan pequeño, y que quizás había que cambiar todo el diseño. Pero al **medir**, descubrimos que el **voltaje de alimentación de los motores era menor al recomendado**. Una vez corregido, el brazo se movió sin problemas. Fue una buena lección: antes de rediseñar, hay que medir.

<div class="fig-row fig-row--portrait fig-row--narrow">
  <figure class="fig">
    <img src="/images/tesis-nbv/proceso/so-arm100-montaje.jpg" alt="Montaje del SO-ARM100 con el soporte del sensor">
    <figcaption>El SO-ARM100 con el soporte montado.</figcaption>
  </figure>
  <figure class="fig">
    <video src="/images/tesis-nbv/proceso/so-arm100-movimiento.mp4" muted playsinline controls></video>
    <figcaption>El brazo moviéndose con el sensor, ya con el voltaje corregido.</figcaption>
  </figure>
</div>

### Las pruebas reales

Con todo funcionando hicimos las pruebas de **sim-to-real**: la política entrenada en simulación, exportada a **ONNX**, controla el brazo real a través de ROS 2 y MoveIt 2. Como el espacio de trabajo del brazo real es más limitado, el cilindro de vistas se reduce a un **arco frontal de 40° con un radio de 0,50 m**.

<figure class="fig">
  <video src="/images/tesis-nbv/proceso/so-arm100-escaneo-lab.mp4" muted playsinline controls></video>
  <figcaption>El brazo real escaneando en el laboratorio.</figcaption>
</figure>

## Resultados

Comparé las políticas aprendidas con **PPO** y **DDQN** contra cuatro estrategias de referencia (*líneas base*) que no aprenden nada:

- **Aleatoria:** elige vistas al azar.
- **Barrido:** recorre las vistas en orden, fila por fila.
- **Espiral:** sube alrededor de la planta en espiral.
- **Anillos:** da vueltas completas a distintas alturas.

| | Resultado |
|---|---|
| **Velocidad de cobertura (simulación)** | PPO y DDQN llegan al **80 % de cobertura 1,9 veces más rápido** que la mejor línea base |
| **Criterio de éxito** | ≥ 97 % de cobertura de la planta |
| **Robot real** | NBV-DDQN comparado con la estrategia aleatoria y el barrido, contra un ground truth medido de forma independiente |

En simulación, las curvas muestran que **las políticas aprendidas suben mucho más rápido al principio**. Las primeras vistas que eligen son las que más información aportan, justo lo que busca un NBV. Las líneas base geométricas necesitan muchas más vistas para llegar al mismo nivel porque recorren posiciones que aportan poco.

<figure class="fig">
  <img src="/images/tesis-nbv/resultados-cobertura-por-vista.png" alt="Cobertura acumulada por vista: PPO y DDQN suben mucho más rápido que las líneas base">
  <figcaption>Cobertura acumulada por número de vistas. PPO y DDQN suben mucho más rápido que las líneas base.</figcaption>
</figure>

<figure class="fig">
  <img src="/images/tesis-nbv/resultados-vs-baselines-fijos.png" alt="Comparación de PPO y DDQN contra líneas base aleatorias y geométricas">
  <figcaption>Comparación de PPO y DDQN contra las líneas base aleatoria y geométricas.</figcaption>
</figure>

<figure class="fig">
  <video src="/images/tesis-nbv/proceso/comparacion-ddpg-ddqn-ppo.mp4" autoplay loop muted playsinline controls></video>
  <figcaption>Reconstrucción secuencial de la misma planta con DDPG, DDQN y PPO.</figcaption>
</figure>

En el **robot real**, la reconstrucción obtenida por NBV-DDQN se comparó con la de un muestreo aleatorio y un barrido fijo, usando como referencia un ground truth de la planta medido de forma independiente. Esto valida que lo aprendido en simulación **se transfiere al brazo físico**.

<figure class="fig">
  <img src="/images/tesis-nbv/resultados-real-vs-baselines.png" alt="Reconstrucción real de NBV-DDQN frente a líneas base aleatoria y barrido, contra ground truth">
  <figcaption>Robot real: la reconstrucción con NBV-DDQN frente a las líneas base aleatoria y barrido, contra el ground truth.</figcaption>
</figure>

## Conclusión

La tesis muestra que un agente de Deep Reinforcement Learning puede aprender **dónde mirar**. Trabajando sobre un mapa semántico de la planta, elige vistas que cubren su estructura **casi el doble de rápido** que las estrategias aleatorias o geométricas. Además, esa política, entrenada completamente en simulación, **funciona en un brazo real de bajo costo**. Esto abre la puerta a sistemas de fenotipado de cultivos más rápidos y baratos, en los que un robot escanea cada planta con pocas vistas bien elegidas.

En lo personal, fue el proyecto más grande que he hecho, y el que más me enseñó. Pasé por simuladores que terminé descartando, por mi primer modelo de machine learning, por una reconstrucción con nvblox que nunca funcionó, por una planta que aparecía de lado, por tres versiones de un soporte y por un brazo que "no podía" hasta que medimos el voltaje. Muchas veces sentí que cada problema era el último, y siempre aparecía otro. Pero ver al brazo real moverse hacia la vista que eligió la política, igual que en la simulación, hizo que todo valiera la pena.

Me llevo la capacidad de **integrar percepción, aprendizaje, simulación y hardware en un solo sistema**, y algo que creo que es aún más importante: la paciencia para seguir depurando cuando nada funciona.

### Defensa (octubre 2026)

<figure class="fig fig--medium">
  <img src="/images/tesis-nbv/proceso/defensa-grupo.jpg" alt="Foto grupal tras la defensa de tesis">
  <figcaption>Después de la defensa, octubre 2026.</figcaption>
</figure>

---

*English:* The story of my thesis: a Deep RL Next-Best-View policy that teaches a LiDAR-equipped robotic arm where to look at a corn plant. I moved from MuJoCo and Gazebo to Isaac Sim / Isaac Lab, and from CSF, RANSAC and PointNet to a Point Transformer v3 segmentation model trained on Crops3D-Maize. After abandoning nvblox, I built the reconstruction on a semantic OctoMap. I designed a 3D-printed LiDAR mount in three iterations and fixed an under-voltage issue on the SO-ARM100. In simulation, PPO and DDQN reach 80 % coverage 1.9× faster than random and geometric baselines, and the policy transfers to the real arm through ROS 2 and MoveIt 2.
