InertiaX Open VBT Dataset
=========================

Version: 2026-12-12 (regenerado automaticamente; citar con la fecha de descarga)
Contenido: 279 atletas, 1788 sesiones, 8135 repeticiones validas + tests de salto.
Origen: mediciones reales con el encoder lineal InertiaX (Chile/LATAM), anonimizadas.

ARCHIVOS
  athletes.csv  athlete_id, age_years, body_mass_kg (redondeado a 5), sport
  sessions.csv  session_id, athlete_id, exercise, day_index (dias desde la primera sesion del atleta)
  reps.csv      session_id, set_number, rep_number, load_kg, mean_velocity_ms (MV),
                mean_propulsive_velocity_ms (MPV), peak_velocity_ms, rom_cm, peak_power_w,
                mean_power_w, rfd_ns, estimated_1rm_kg, velocity_loss_pct
  jumps.csv     athlete_id, test_type (cmj/sj/dj), jump_height_cm, flight_time_s,
                contact_time_s, rsi, drop_height_cm, peak_power_w

METODOLOGIA (referencias)
  MV media concentrica: Sanchez-Medina & Gonzalez-Badillo (2010).
  MPV: corte propulsivo a(t) < -g, Gonzalez-Badillo & Sanchez-Medina (2010).
  1RM estimado: interpolacion tabla velocidad-%1RM por ejercicio (Jidovtseff et al., 2011).
  Potencia pico: P = m(g+a)v.  RFD: Aagaard et al. (2002).
  Velocity loss: % vs la mejor MV del set.

LIMPIEZA
  Cargas 0-400 kg; MV 0.05-3.5 m/s; ROM 2-250 cm; saltos 5-90 cm.
  peak_velocity vacio cuando el registro historico era inconsistente (peak < MV).
  Campos de texto libre (sport/exercise) usados por una sola cuenta salen como "custom".

LIMITACIONES (IMPORTANTE)
  Son datos de CAMPO, no de laboratorio: la carga (kg) la ingresa cada usuario a mano
  y el sistema no puede impedir repeticiones no genuinas (cable movido sin carga,
  tirones, cargas mal escritas). Pese a los filtros, PUEDEN PERSISTIR VALORES EXTREMOS
  O ERRONEOS. Por ley de los grandes numeros el ruido individual pesa poco en los
  agregados (promedios, distribuciones y tendencias siguen siendo representativos).
  Para analisis fino se asume la depuracion estandar de outliers por parte del
  investigador (percentiles, rangos fisiologicos por ejercicio). No tomar filas
  individuales extremas como records verificados.

ANONIMIZACION
  Sin nombres, correos ni ids reales. Pseudonimos A###/S#####.
  Fechas relativas por atleta (day_index). Edad en anos, peso redondeado a 5 kg.
  Sin vinculo al entrenador/cuenta. Sin notas de texto libre.

LICENCIA
  Creative Commons Attribution 4.0 (CC BY 4.0).
  Cita sugerida: "InertiaX Open VBT Dataset, InertiaX SpA, 2026-12-12, sistema.inertiax.pro/datos-abiertos".

Contacto: inertiaxspa@gmail.com
