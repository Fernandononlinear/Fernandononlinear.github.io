---
title: "Robotic Systems × Aceros AZA — Visión artificial en terreno"
excerpt: "De armar una NVIDIA Jetson a instalar una cámara industrial sobre la línea de Aceros AZA: la historia de mi primer proyecto en Robotic Systems Chile."
collection: portfolio
permalink: /portfolio/robotic-systems-aza/
---

**Robotic Systems Chile · Proyecto para Aceros AZA, Colina · Dic 2025 – Feb 2026**

Llegué a Robotic Systems con ganas de llevar lo que había aprendido en la universidad a un problema real, y el primer proyecto que me tocó fue para **Aceros AZA**. El objetivo era un sistema de visión artificial que, con una cámara industrial y un computador en el borde, midiera el **ángulo de salida del trefilado** directamente en la planta. Este es el camino que recorrí, con varios tropiezos, hasta dejarlo funcionando en terreno.

**Tecnologías:** NVIDIA Jetson (Seeed Studio reComputer), JetPack / Ubuntu, cámara Baumer, Baumer neoAPI, OpenCV, Python, HMI de escritorio.

---

## 1. Aprender a usar las Jetson

Mis primeras semanas fueron con las **NVIDIA Jetson**. Primero tuve que aprender a armarlas: la placa, el disipador y la carcasa.

<div class="fig-row fig-row--portrait fig-row--narrow">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/jetson-orin-placa.jpg" alt="La placa Jetson con su disipador y ventilador.">
    <figcaption>La placa Jetson con su disipador y ventilador.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/robotic-systems-aza/jetson-reComputer.jpg" alt="El reComputer de Seeed Studio, abierto.">
    <figcaption>El reComputer de Seeed Studio, abierto.</figcaption>
  </figure>
</div>

<figure class="fig fig--medium">
  <img src="/images/robotic-systems-aza/jetson-carcasa.jpg" alt="Armando la carcasa.">
  <figcaption>Armando la carcasa.</figcaption>
</figure>

## 2. Instalar el sistema operativo… dos veces

Aquí aparecieron los principales problemas. NVIDIA tiene un **SDK Manager** para instalar JetPack, pero está pensado para las Jetson estándar. La que yo usaba era un **reComputer de Seeed Studio**, que necesita una imagen del sistema operativo específica para esa placa. Yo no lo sabía, así que me equivoqué varias veces y perdí bastante tiempo tratando de entender por qué no lograba iniciar el sistema.

<div class="fig-row fig-row--landscape">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/jetpack-sdk-manager.jpg" alt="NVIDIA SDK Manager: pensado para Jetson estándar, no para mi placa.">
    <figcaption>NVIDIA SDK Manager: pensado para Jetson estándar, no para mi placa.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/robotic-systems-aza/jetpack-verificacion.jpg" alt="Verificando la versión de JetPack instalada.">
    <figcaption>Verificando la versión de JetPack instalada.</figcaption>
  </figure>
</div>

Cuando por fin arrancó, aparecieron otros problemas: los permisos de administrador y de usuario en distintas carpetas, y un navegador que no abría. Buscando en los foros de NVIDIA encontré a [gente con el mismo error](https://forums.developer.nvidia.com/t/jetson-orin-nano-browser-issue/338580). El problema venía de la versión de `snapd` que traía esa versión de JetPack, y la solución era volver a una revisión anterior:

```bash
snap download snapd --revision=24724
sudo snap ack snapd_24724.assert
sudo snap install snapd_24724.snap
```

Al principio ni siquiera podía ejecutar `snap ack` por los mismos problemas de permisos, así que tuve que resolver eso primero. Una vez instalada esa versión, el navegador funcionó y por fin pude conectarme a internet.

Luego conecté la **cámara Baumer** al puerto Ethernet para comunicarme con ella, y no respondía. Después de investigar, me di cuenta de que la versión del sistema que había instalado no inicializaba el puerto Ethernet de la placa, que tenía dos. Me tocó repetir todo el proceso con la versión correcta del sistema operativo. Al final, el enlace con la cámara quedó funcionando a 1 Gb/s.

<figure class="fig fig--medium">
  <img src="/images/robotic-systems-aza/ethernet-1gbps.jpg" alt="Por fin: el puerto Ethernet funcionando a 1000 Mb/s con la versión correcta del sistema.">
  <figcaption>Por fin: el puerto Ethernet funcionando a 1000 Mb/s con la versión correcta del sistema.</figcaption>
</figure>

## 3. La cámara Baumer y neoAPI

Con la Jetson lista, configuré el **SDK de Baumer** y trabajé principalmente con la librería **neoAPI** para controlar la cámara: exposición, ganancia, adquisición de imágenes y los parámetros necesarios para obtener una imagen útil para el modelo.

<div class="fig-row fig-row--portrait fig-row--narrow">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/camara-baumer.jpg" alt="La cámara industrial Baumer con su lente.">
    <figcaption>La cámara industrial Baumer con su lente.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/robotic-systems-aza/pruebas-camara.jpg" alt="Pruebas de la cámara en la oficina.">
    <figcaption>Pruebas de la cámara en la oficina.</figcaption>
  </figure>
</div>

<figure class="fig fig--medium">
  <img src="/images/robotic-systems-aza/pruebas-adquisicion.jpg" alt="Pruebas de adquisición: configurando la cámara desde neoAPI.">
  <figcaption>Pruebas de adquisición: configurando la cámara desde neoAPI.</figcaption>
</figure>

## 4. El modelo: ángulo de salida del trefilado

En paralelo trabajé con **OpenCV** para desarrollar un modelo de ML que identificara el **ángulo de salida del trefilado** a partir de las imágenes de la cámara.

<figure class="fig fig--medium">
  <img src="/images/robotic-systems-aza/modelo-angulo-deteccion.jpg" alt="Primeras pruebas: el modelo marca el punto de salida sobre la circunferencia y calcula el ángulo.">
  <figcaption>Primeras pruebas: el modelo marca el punto de salida sobre la circunferencia y calcula el ángulo.</figcaption>
</figure>

<figure class="fig">
  <img src="/images/robotic-systems-aza/modelo-angulo-analisis.jpg" alt="Herramienta de calibración: a la izquierda, la ROI con el punto de salida (S), el fin del arco (E) y el centroide (C). A la derecha, la señal del perímetro en coordenadas polares, de donde se obtiene el ángulo.">
  <figcaption>Herramienta de calibración: a la izquierda, la ROI con el punto de salida (S), el fin del arco (E) y el centroide (C). A la derecha, la señal del perímetro en coordenadas polares, de donde se obtiene el ángulo.</figcaption>
</figure>

## 5. Despliegue en terreno — Aceros AZA

Con el modelo y la cámara listos, tocaba desplegar en la planta, y fue la parte que más disfruté. Trabajé en terreno instalando la cámara dentro de su **carcasa refrigerada**, preparada para aguantar las altas temperaturas de la línea, y configurando su sistema de enfriamiento. Ajusté la posición de la cámara para que apuntara directamente a la **región de interés (ROI)** y luego hicimos las pruebas de adquisición y del modelo con la línea en operación. Las condiciones reales de iluminación y temperatura no son las de la oficina, así que tuve que ajustar el modelo a las características del ambiente.

<div class="fig-row fig-row--portrait fig-row--narrow">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/aceros-aza-laminacion-colina.jpg" alt="Aceros AZA, planta Colina.">
    <figcaption>Aceros AZA, planta Colina.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/robotic-systems-aza/camara-instalada.jpg" alt="La cámara instalada en altura, apuntando a la línea.">
    <figcaption>La cámara instalada en altura, apuntando a la línea.</figcaption>
  </figure>
</div>

<div class="fig-row fig-row--portrait fig-row--narrow">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/montaje-camara.jpg" alt="Montaje de la cámara sobre la línea.">
    <figcaption>Montaje de la cámara sobre la línea.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/robotic-systems-aza/instalacion-terreno.jpg" alt="Trabajo de instalación en terreno.">
    <figcaption>Trabajo de instalación en terreno.</figcaption>
  </figure>
</div>

<div class="fig-row fig-row--portrait fig-row--narrow">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/gabinete-instalacion.jpg" alt="Gabinete y cableado de la instalación.">
    <figcaption>Gabinete y cableado de la instalación.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/robotic-systems-aza/linea-laminacion.jpg" alt="Revisando la imagen de la cámara junto a la línea.">
    <figcaption>Revisando la imagen de la cámara junto a la línea.</figcaption>
  </figure>
</div>

<div class="fig-row fig-row--portrait fig-row--narrow">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/vista-camara-baumer.jpg" alt="Vista previa de la cámara en planta.">
    <figcaption>Vista previa de la cámara en planta.</figcaption>
  </figure>
  <figure class="fig">
    <video src="/images/robotic-systems-aza/camara-baumer-en-vivo.mp4" muted playsinline controls></video>
    <figcaption>La cámara en vivo durante las pruebas.</figcaption>
  </figure>
</div>

## 6. HMI para el operador

Por último desarrollé una **HMI** (AZA Analyzer) para que el usuario pudiera ver la salida del sistema con el ángulo de salida detectado.

<div class="fig-row fig-row--landscape">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/aza-analyzer-inicio.jpg" alt="Pantalla de inicio de la HMI.">
    <figcaption>Pantalla de inicio de la HMI.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/robotic-systems-aza/aza-analyzer-registro.jpg" alt="Vista de los registros y el ángulo detectado.">
    <figcaption>Vista de los registros y el ángulo detectado.</figcaption>
  </figure>
</div>

<figure class="fig fig--medium">
  <img src="/images/robotic-systems-aza/aza-analyzer-desarrollo.jpg" alt="Desarrollando y probando la HMI en el equipo de planta.">
  <figcaption>Desarrollando y probando la HMI en el equipo de planta.</figcaption>
</figure>

## Una salida: Komatsu

Además del proyecto con AZA, el trabajo en Robotic Systems también incluyó salidas a terreno. En una de ellas visitamos **Komatsu**, donde pudimos ver de cerca sus enormes camiones mineros. Fue una buena oportunidad para conocer la escala de las operaciones en las que se aplica la automatización y la robótica en minería.

<div class="fig-row fig-row--contain">
  <figure class="fig">
    <img src="/images/robotic-systems-aza/komatsu-visita.jpg" alt="Frente a un camión minero Komatsu 930E">
    <figcaption>Frente a un camión minero Komatsu 930E.</figcaption>
  </figure>
  <figure class="fig">
    <img src="/images/robotic-systems-aza/komatsu-camion.jpg" alt="Camión minero Komatsu en exhibición">
    <figcaption>El camión en exhibición: su tamaño impresiona.</figcaption>
  </figure>
</div>

## Lo que me llevo

Fue un proyecto muy entretenido en el que aprendí muchísimo. Hice todo el recorrido: desde pelear con el sistema operativo de una placa nueva, pasando por los foros, hasta ver el modelo funcionando sobre una línea industrial real. Sobre todo aprendí que en terreno los problemas no vienen documentados, y que buena parte del trabajo es investigar, equivocarse y volver a intentarlo con lo aprendido.

---

*English:* My first project at Robotic Systems Chile, for Aceros AZA. I learned to assemble and flash NVIDIA Jetson devices. I lost time to the Seeed Studio reComputer needing its own OS image, to a snapd bug that broke the browser (fixed by downgrading snapd), and to a first OS image that didn't bring up the board's Ethernet ports. Then I configured a Baumer industrial camera with neoAPI and built an OpenCV-based ML model to measure the wire-drawing exit angle. On site, I installed the camera in a cooled housing, aimed it at the ROI, tuned the model to real plant conditions, and built an HMI showing the detected angle to operators.
